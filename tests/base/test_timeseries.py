"""The along-axis fitting / calculus kernels directly (issue #1377).

``tests/netcdf/ugrid/test_alongtime_fitting.py`` drives these through ``MeshDataset``, which
validates its own arguments first — so the kernels' **own** guards never fire from above and
their contract goes untested. These are the kernels' documented reuse surface (the raster side
is the stated next consumer), so they are tested here on their own terms: the guards, the
coordinate normalisation, and the ``axis`` handling that a mesh dataset never exercises because
its time axis is always leading.
"""

import numpy as np
import pytest

from pyramids.base._timeseries import (
    cumulative_integrate_axis,
    curvefit_axis,
    differentiate_axis,
    integrate_axis,
    interp_axis,
    numeric_coordinate,
    polyfit_axis,
    rank_axis,
)

pytestmark = pytest.mark.core


class TestNumericCoordinate:
    """Turning whatever an axis coordinate is into numbers."""

    def test_numbers_pass_through_as_float(self):
        assert numeric_coordinate([1, 2, 3]).tolist() == pytest.approx([1.0, 2.0, 3.0])

    def test_datetime64_becomes_seconds_from_the_first_stamp(self):
        """A derivative then comes out per second, which is the physically useful unit."""
        stamps = np.array(
            ["2001-01-01", "2001-01-02", "2001-01-03"], dtype="datetime64[ns]"
        )
        assert numeric_coordinate(stamps).tolist() == pytest.approx(
            [0.0, 86400.0, 172800.0]
        )

    def test_a_list_of_datetimes_arrives_as_object_dtype_and_still_works(self):
        """`time_values` hands over a list, so object dtype is the normal case here."""
        stamps = [
            np.datetime64("2001-01-01"),
            np.datetime64("2001-01-02"),
        ]
        assert numeric_coordinate(stamps).tolist() == pytest.approx([0.0, 86400.0])

    def test_an_object_array_of_numbers_falls_back_to_floats(self):
        assert numeric_coordinate(np.array([1, 2.5], dtype=object)).tolist() == (
            pytest.approx([1.0, 2.5])
        )

    def test_a_coordinate_that_is_neither_is_refused(self):
        """Rather than fitting against something meaningless."""
        with pytest.raises(ValueError, match="numbers or datetimes"):
            numeric_coordinate(np.array(["not", {"a": 1}], dtype=object))

    def test_the_first_stamp_is_the_origin_not_the_epoch(self):
        """So a 2050 axis does not come back as an enormous number."""
        stamps = np.array(["2050-06-01", "2050-06-02"], dtype="datetime64[ns]")
        assert numeric_coordinate(stamps)[0] == 0.0


class TestPolyfitAxis:
    """Closed-form fitting, including along a non-leading axis."""

    def test_it_fits_along_a_trailing_axis(self):
        """The mesh always passes axis=0, so this path is only covered here."""
        values = np.array([[0.0, 10.0, 20.0], [0.0, 20.0, 40.0]])  # time on axis 1
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1, axis=1)
        assert coeffs.shape == (2, 2), "axis 1 becomes the coefficient axis"
        assert coeffs[:, 0].tolist() == pytest.approx([10.0, 20.0]), "slopes"

    def test_a_negative_degree_is_refused(self):
        with pytest.raises(ValueError, match="non-negative"):
            polyfit_axis(np.zeros((3, 2)), [0.0, 1.0, 2.0], -1)

    def test_too_few_steps_for_the_degree_is_refused(self):
        with pytest.raises(ValueError, match="at least 3 steps"):
            polyfit_axis(np.zeros((2, 2)), [0.0, 1.0], 2)

    def test_degree_zero_is_the_mean(self):
        values = np.array([[0.0, 0.0], [10.0, 20.0]])
        assert polyfit_axis(values, [0.0, 1.0], 0)[0].tolist() == pytest.approx(
            [5.0, 10.0]
        )


class TestCurvefitAxis:
    """Per-element fitting of an arbitrary model."""

    @staticmethod
    def _line(x, a, b):
        return a * x + b

    def test_it_recovers_an_exact_line(self):
        values = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
        fitted = curvefit_axis(values, [0.0, 1.0, 2.0], self._line)
        assert fitted[0].tolist() == pytest.approx([2.0, 2.0], rel=1e-6), "slopes"
        assert fitted[1].tolist() == pytest.approx([0.0, 1.0], rel=1e-6), "intercepts"

    def test_too_few_finite_points_for_the_parameter_count_yields_nan(self):
        """Two parameters cannot be fitted through one finite point, so that column is NaN
        rather than an exception that loses the other columns."""
        values = np.array([[0.0, 1.0], [np.nan, 3.0], [np.nan, 5.0]])
        fitted = curvefit_axis(values, [0.0, 1.0, 2.0], self._line)
        assert np.isnan(fitted[:, 0]).all(), "one finite point, two parameters"
        assert np.isfinite(fitted[:, 1]).all(), "the other column still fits"

    def test_a_non_converging_element_yields_nan_without_losing_the_others(self):
        """The guarantee the docstring makes: a per-element failure is per element.

        Column 0 oscillates, which an exponential genuinely cannot fit - scipy raises
        `RuntimeError: Optimal parameters not found` - while column 1 is an exact
        exponential. The call must come back with column 0 NaN and column 1 fitted.
        """

        def exponential(x, a, b):
            return a * np.exp(b * x)

        x = np.arange(5.0)
        oscillating = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
        clean = 2.0 * np.exp(0.5 * x)
        values = np.stack([oscillating, clean], axis=1)
        fitted = curvefit_axis(values, x, exponential)
        assert np.isnan(fitted[:, 0]).all(), (
            "the unfittable column is NaN, not an error"
        )
        assert fitted[:, 1].tolist() == pytest.approx([2.0, 0.5], rel=1e-6), (
            "the fittable column still comes back"
        )

    def test_a_model_that_raises_is_treated_the_same_way(self):
        """A model the data cannot support raises rather than failing to converge; both are
        per-element failures and both leave that element NaN."""

        def broken(x, a, b):
            raise TypeError("this model cannot be evaluated")

        fitted = curvefit_axis(np.array([[1.0], [2.0], [3.0]]), [0.0, 1.0, 2.0], broken)
        assert np.isnan(fitted).all(), "no column could be fitted"
        assert fitted.shape == (2, 1), "the parameter shape is still reported"

    def test_p0_sets_the_parameter_count(self):
        values = np.array([[0.0], [2.0], [4.0]])
        fitted = curvefit_axis(values, [0.0, 1.0, 2.0], self._line, p0=[1.0, 0.0])
        assert fitted.shape == (2, 1)


class TestCalculusGuards:
    """Each calculus kernel needs two steps; the dataset checks first, so test here."""

    def test_differentiate_needs_two_steps(self):
        with pytest.raises(ValueError, match="at least two steps"):
            differentiate_axis(np.zeros((1, 2)), [0.0])

    def test_integrate_needs_two_steps(self):
        with pytest.raises(ValueError, match="at least two steps"):
            integrate_axis(np.zeros((1, 2)), [0.0])

    def test_cumulative_integrate_needs_two_steps(self):
        with pytest.raises(ValueError, match="at least two steps"):
            cumulative_integrate_axis(np.zeros((1, 2)), [0.0])

    def test_interp_needs_two_source_steps(self):
        with pytest.raises(ValueError, match="at least two steps"):
            interp_axis(np.zeros((1, 2)), [0.0], [0.0, 0.5])


class TestCalculusAlongAnotherAxis:
    """The `axis` argument, which the mesh never exercises."""

    def test_differentiate_on_a_trailing_axis(self):
        values = np.array([[0.0, 10.0, 20.0]])
        assert np.allclose(
            differentiate_axis(values, [0.0, 1.0, 2.0], axis=1), [[10.0, 10.0, 10.0]]
        )

    def test_integrate_on_a_trailing_axis_removes_it(self):
        values = np.array([[0.0, 10.0, 20.0]])
        result = integrate_axis(values, [0.0, 1.0, 2.0], axis=1)
        assert result.shape == (1,)
        assert result.tolist() == pytest.approx([20.0])

    def test_rank_on_a_trailing_axis(self):
        values = np.array([[30.0, 10.0, 20.0]])
        assert np.allclose(rank_axis(values, axis=1), [[3.0, 1.0, 2.0]])

    def test_interp_on_a_trailing_axis(self):
        values = np.array([[0.0, 10.0, 20.0]])
        result = interp_axis(values, [0.0, 1.0, 2.0], [0.5, 1.5], axis=1)
        assert np.allclose(result, [[5.0, 15.0]])


class TestUnevenSpacing:
    """What passing the coordinate explicitly buys."""

    def test_differentiate_honours_the_spacing(self):
        """Steps at 0, 1, 3: the same value change over twice the gap is half the rate."""
        values = np.array([0.0, 10.0, 20.0])
        assert differentiate_axis(values, [0.0, 1.0, 3.0])[-1] == pytest.approx(5.0)

    def test_integrate_honours_the_spacing(self):
        """Trapezoids over 0->1 and 1->3: 5 + 30 = 35, not the 20 a uniform step gives."""
        values = np.array([0.0, 10.0, 20.0])
        assert integrate_axis(values, [0.0, 1.0, 3.0]) == pytest.approx(35.0)


class TestRankAxis:
    """Ranking, and what it does with gaps."""

    def test_ranks_count_from_one_with_ties_averaged(self):
        values = np.array([5.0, 5.0, 9.0])
        assert rank_axis(values).tolist() == pytest.approx([1.5, 1.5, 3.0])

    def test_nan_stays_nan(self):
        """A missing value has no rank; it must not be ranked as if it were the largest."""
        result = rank_axis(np.array([1.0, np.nan, 3.0]))
        assert np.isnan(result[1]), "the gap keeps no rank"


class TestInterpAxis:
    """Interpolation, and the no-extrapolation contract."""

    def test_it_interpolates_linearly(self):
        values = np.array([0.0, 10.0])
        assert interp_axis(values, [0.0, 1.0], [0.25, 0.5]).tolist() == pytest.approx(
            [2.5, 5.0]
        )

    def test_it_does_not_extrapolate(self):
        result = interp_axis(np.array([0.0, 10.0]), [0.0, 1.0], [2.0])
        assert np.isnan(result).all(), "outside the span is a gap, not an extrapolation"

    def test_an_unsorted_source_is_handled(self):
        """`assume_sorted=False` is passed, so a descending axis still interpolates."""
        values = np.array([10.0, 0.0])
        assert interp_axis(values, [1.0, 0.0], [0.5]).tolist() == pytest.approx([5.0])

    def test_datetime_axes_on_both_sides(self):
        """Source and target are normalised the same way, so two date axes line up."""
        source = np.array(["2001-01-01", "2001-01-03"], dtype="datetime64[ns]")
        target = np.array(["2001-01-02"], dtype="datetime64[ns]")
        values = np.array([0.0, 10.0])
        assert interp_axis(values, source, target).tolist() == pytest.approx([5.0])


class TestPolyfitMissingValues:
    """Fitting must survive the masking convention the mesh itself uses (review H1).

    `np.polyfit` on the whole `(n_time, n_elements)` block fails in LAPACK the moment any one
    element holds a non-finite value - so "mask the dry cells, then fit a trend map", which is
    the use the docstring advertises, hard-failed with `LinAlgError` on any real output.
    """

    def test_one_nan_does_not_fail_the_whole_fit(self):
        """The finite column must still come back fitted."""
        values = np.array([[1.0, 1.0], [2.0, np.nan], [3.0, 3.0]])
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1)
        assert coeffs[:, 0].tolist() == pytest.approx([1.0, 1.0]), "clean column fits"

    def test_a_column_with_enough_finite_steps_is_fitted_from_them(self):
        """Two finite points are enough for a degree-1 fit, so the gap is simply skipped."""
        values = np.array([[0.0], [np.nan], [20.0]])
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1)
        assert coeffs[:, 0].tolist() == pytest.approx([10.0, 0.0]), (
            "fit through 0 and 20"
        )

    def test_a_column_with_too_few_finite_steps_is_nan(self):
        """One point cannot define a line; that column reports NaN, not an exception."""
        values = np.array([[1.0, 1.0], [np.nan, 2.0], [np.nan, 3.0]])
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1)
        assert np.isnan(coeffs[:, 0]).all(), "one finite step, degree 1"
        assert coeffs[:, 1].tolist() == pytest.approx([1.0, 1.0]), (
            "the other still fits"
        )

    def test_an_all_nan_column_is_nan(self):
        values = np.array([[np.nan], [np.nan], [np.nan]])
        assert np.isnan(polyfit_axis(values, [0.0, 1.0, 2.0], 1)).all()

    def test_the_declared_nodata_is_excluded(self):
        """Fitting through -9999 produced an intercept of 5001 as though it were data."""
        values = np.array([[1.0, 1.0], [2.0, -9999.0], [3.0, 3.0]])
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1, nodata=-9999.0)
        assert coeffs[:, 1].tolist() == pytest.approx([1.0, 1.0]), (
            "the sentinel is skipped, so the remaining two points give slope 1"
        )

    def test_an_all_finite_block_is_unchanged_by_the_new_path(self):
        """The fast path must give exactly what the old block fit gave."""
        values = np.array([[0.0, 0.0], [10.0, 20.0], [20.0, 40.0]])
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1)
        assert coeffs[0].tolist() == pytest.approx([10.0, 20.0])
        assert coeffs[1].tolist() == pytest.approx([0.0, 0.0])

    def test_a_value_rounding_onto_a_near_sentinel_is_still_fitted(self):
        """A near-2**53 int64 value that rounds onto the sentinel in float64 stays a data point.

        Masking must happen in the source dtype before the float64 cast: casting first lands the
        real `2**53 + 1` on the same float as the sentinel and drops it, leaving one finite step
        and an all-NaN fit. Masking in the source dtype keeps it, so the two real points fit.
        """
        sentinel = 2**53
        values = np.array([sentinel + 1, 10, sentinel], dtype="int64").reshape(3, 1)
        coeffs = polyfit_axis(values, [0.0, 1.0, 2.0], 1, nodata=sentinel)
        assert np.all(np.isfinite(coeffs[:, 0])), (
            "the real value is kept, so the fit is defined"
        )
        assert coeffs[1, 0] == pytest.approx(float(sentinel + 1)), (
            "the line through (0, 2**53+1) and (1, 10) has intercept 2**53+1"
        )


class TestModelCalendarCoordinates:
    """A model-calendar axis must be usable by the calculus members (review H2).

    `360_day` is the standard model-bookkeeping calendar and `convert_calendar("360_day")`
    produces exactly these stamps, so routing them through `datetime64` - which has no
    29/30 February - made numpy raise `SystemError`, the least actionable exception class
    there is, out of every calculus member.
    """

    @pytest.mark.parametrize(
        "calendar, day",
        [("360_day", 30), ("360_day", 29), ("all_leap", 29)],
        ids=["360_day-feb30", "360_day-feb29", "all_leap-feb29"],
    )
    def test_a_date_with_no_gregorian_equivalent_is_handled(self, calendar, day):
        """A model-calendar date numpy cannot represent is still measured.

        Args:
        calendar: The CF calendar of the stamps.
        day: A February day that calendar has and the Gregorian one does not.
        """
        import cftime

        stamps = [
            cftime.datetime(2001, 2, 28, calendar=calendar),
            cftime.datetime(2001, 2, day, calendar=calendar),
        ]
        result = numeric_coordinate(stamps)
        assert result[0] == 0.0, "the first stamp is the origin"
        assert result[1] == pytest.approx((day - 28) * 86400.0), (
            "spacing comes from the calendar's own arithmetic"
        )

    def test_a_360_day_month_boundary_spans_30_days(self):
        """The point of a 360-day calendar: every month is 30 days, so the kernels must not
        silently use Gregorian month lengths."""
        import cftime

        stamps = [
            cftime.datetime(2001, 1, 1, calendar="360_day"),
            cftime.datetime(2001, 2, 1, calendar="360_day"),
        ]
        assert numeric_coordinate(stamps)[1] == pytest.approx(30 * 86400.0)

    def test_differentiate_works_on_a_360_day_axis(self):
        """The end-to-end failure: every calculus member died with SystemError."""
        import cftime

        stamps = [
            cftime.datetime(2001, 2, 28 + offset, calendar="360_day")
            for offset in (0, 1, 2)
        ]
        values = np.array([0.0, 86400.0, 172800.0])
        result = differentiate_axis(values, stamps)
        assert result.tolist() == pytest.approx([1.0, 1.0, 1.0]), "one unit per second"


class TestRankExcludesMissing:
    """Ranking must not rank the sentinel (review M1).

    The docstring claims parity with the cube's `rank`, which excludes "the declared no-data
    value or NaN" and returns them as no-data. Ranking -9999 as the smallest value shifts every
    real rank by one, so the whole answer is wrong, not just the sentinel's entry.
    """

    def test_the_sentinel_is_excluded_and_the_real_ranks_are_unshifted(self):
        result = rank_axis(np.array([-9999.0, 1.0, 2.0]), nodata=-9999.0)
        assert np.isnan(result[0]), "the sentinel has no rank"
        assert result[1:].tolist() == pytest.approx([1.0, 2.0]), (
            "the two real values rank 1 and 2, not 2 and 3"
        )

    def test_nan_is_excluded_the_same_way(self):
        result = rank_axis(np.array([np.nan, 1.0, 2.0]))
        assert np.isnan(result[0])
        assert result[1:].tolist() == pytest.approx([1.0, 2.0])

    def test_pct_reports_a_fraction(self):
        """The cube's `rank` offers `pct=`; the parity claim needs it to exist."""
        result = rank_axis(np.array([10.0, 20.0, 30.0, 40.0]), pct=True)
        assert result.tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0])

    def test_pct_divides_by_the_usable_count_not_the_axis_length(self):
        """With a gap present, the top real value must still reach 1.0."""
        result = rank_axis(np.array([np.nan, 10.0, 20.0]), pct=True)
        assert result[1:].tolist() == pytest.approx([0.5, 1.0])

    def test_an_all_missing_series_is_all_nan(self):
        assert np.isnan(rank_axis(np.array([-9999.0, -9999.0]), nodata=-9999.0)).all()

    def test_a_value_rounding_onto_a_near_sentinel_is_still_ranked(self):
        """A near-2**53 int64 value that rounds onto the sentinel in float64 keeps its rank.

        Ranking casts to float64, where ``2**53`` and ``2**53 + 1`` are the same float. Masking
        after the cast would drop the real ``2**53 + 1`` as if it were the sentinel; masking in
        the source dtype first excludes only the true sentinel, matching ``gaps_as_nan``.
        """
        sentinel = 2**53
        values = np.array([sentinel + 1, 10, sentinel], dtype="int64")
        result = rank_axis(values, nodata=sentinel)
        assert np.isnan(result[2]), "the true sentinel has no rank"
        assert result[0] == pytest.approx(2.0), (
            "sentinel + 1 is the largest real value -> rank 2"
        )
        assert result[1] == pytest.approx(1.0), (
            "10 is the smallest real value -> rank 1"
        )


class TestCurvefitParameterCounting:
    """The parameter count must come from the fittable parameters only (review M4)."""

    def test_keyword_only_parameters_are_not_counted_as_fitted(self):
        """`def m(x, a, b, *, scale=1.0)` has two fitted parameters, not three. Counting
        `scale` produced a raw numpy broadcast error from the result assignment."""

        def model(x, a, b, *, scale=1.0):
            return scale * (a * x + b)

        fitted = curvefit_axis(np.array([[0.0], [1.0], [2.0]]), [0.0, 1.0, 2.0], model)
        assert fitted.shape == (2, 1), f"expected 2 parameters, got {fitted.shape[0]}"

    def test_a_variadic_model_is_refused_with_the_documented_error(self):
        """`def m(x, *p)` cannot have its parameter count inferred; the docstring says this
        raises ValueError naming p0, but it silently returned all-NaN instead."""

        def variadic(x, *p):
            return x * 0.0

        with pytest.raises(ValueError, match="p0"):
            curvefit_axis(np.array([[0.0], [1.0], [2.0]]), [0.0, 1.0, 2.0], variadic)

    def test_p0_makes_a_variadic_model_fittable(self):
        """With the count supplied explicitly there is nothing to infer."""

        def variadic(x, *p):
            return p[0] * x + p[1]

        fitted = curvefit_axis(
            np.array([[0.0], [2.0], [4.0]]), [0.0, 1.0, 2.0], variadic, p0=[1.0, 0.0]
        )
        assert fitted.shape == (2, 1)
        assert fitted[:, 0].tolist() == pytest.approx([2.0, 0.0], rel=1e-6)

    def test_parameters_with_defaults_are_still_fitted(self):
        """A default is a starting value, not a reason to exclude the parameter."""

        def model(x, a=1.0, b=1.0):
            return a * x + b

        fitted = curvefit_axis(np.array([[1.0], [3.0], [5.0]]), [0.0, 1.0, 2.0], model)
        assert fitted.shape == (2, 1)
        assert fitted[:, 0].tolist() == pytest.approx([2.0, 1.0], rel=1e-6)


class TestCoordinateEdgeCases:
    """Coordinates the branch itself makes reachable (round 2 M9, L6, L7, L9)."""

    def test_a_mixed_calendar_axis_is_refused_with_a_message(self):
        """cftime refuses to subtract across calendars and says so in its own terms. The axis
        is reachable - `convert_calendar` produces one calendar, `concat` can bring another."""
        import cftime

        stamps = [
            cftime.datetime(2001, 1, 1, calendar="standard"),
            cftime.datetime(2001, 1, 2, calendar="noleap"),
        ]
        with pytest.raises(ValueError, match="mixes calendars"):
            numeric_coordinate(stamps)

    def test_the_message_names_both_calendars_and_the_remedy(self):
        import cftime

        stamps = [
            cftime.datetime(2001, 1, 1, calendar="360_day"),
            cftime.datetime(2001, 1, 2, calendar="noleap"),
        ]
        with pytest.raises(ValueError, match="convert_calendar") as info:
            numeric_coordinate(stamps)
        message = str(info.value)
        assert "360_day" in message
        assert "noleap" in message

    def test_a_ufunc_model_is_refused(self):
        """A ufunc exposes a signature, but it is numpy's own keywords (`out`, `where`, ...),
        so counting it gave `np.add` two "fitted" parameters and an all-NaN result."""
        with pytest.raises(ValueError, match="is a numpy ufunc"):
            curvefit_axis(np.array([[1.0], [2.0], [3.0]]), [0.0, 1.0, 2.0], np.add)

    def test_a_real_model_is_unaffected_by_the_ufunc_check(self):
        fitted = curvefit_axis(
            np.array([[1.0], [3.0], [5.0]]), [0.0, 1.0, 2.0], lambda x, m, c: m * x + c
        )
        assert fitted[:, 0].tolist() == pytest.approx([2.0, 1.0], rel=1e-6)

    def test_a_rank_deficient_fit_surfaces_numpys_warning(self):
        """`RankWarning` reaches the caller rather than being swallowed (#1724).

        It depends on the design matrix — the coordinate alone — so it flags a genuinely fragile
        fit, and hiding it would leave a caller a fit with no hint it is ill-conditioned. xarray's
        `polyfit` does not suppress it either, and NetCDFBase's `polyfit` relies on it reaching through.
        A 1970-epoch time axis counted in seconds, fitted at a high degree, is the ordinary trigger.
        """
        seconds = [1.7e9 + 86400.0 * step for step in range(6)]
        values = np.arange(6, dtype="float64").reshape(6, 1)
        with pytest.warns(np.exceptions.RankWarning):
            polyfit_axis(values, seconds, 4)

    def test_a_two_dimensional_coordinate_is_flattened_to_one_origin(self):
        """The datetime64 branch subtracted `array[0]` - a whole row of a 2-D coordinate, so
        each column got its own origin - while the cftime branch took one scalar. Both now
        ravel first, which also makes the "1-D float64 coordinate" the docstring promises
        actually true."""
        stamps = np.array(
            [["2001-01-01", "2001-01-02"], ["2001-01-03", "2001-01-04"]],
            dtype="datetime64[ns]",
        )
        result = numeric_coordinate(stamps)
        assert result.shape == (4,), f"expected a 1-D coordinate, got {result.shape}"
        assert result[0] == 0.0, "measured from the single first stamp"
        assert result[1] == pytest.approx(86400.0)
        assert result[3] == pytest.approx(3 * 86400.0)


class TestUnreadableSignature:
    """A callable with no signature at all (round 2 /test coverage gap).

    The ufunc check catches numpy's own callables; this is the other arm - a C callable that
    exposes nothing for `inspect.signature` to read, where the count cannot be inferred and
    `p0` is the only way through.
    """

    def test_a_callable_with_no_signature_raises_the_documented_error(self):
        from pyramids.base._timeseries import _fit_parameter_count

        # `range` is a C type whose signature `inspect.signature` refuses outright - checked
        # rather than assumed, since several builtins (`len`, `print`, `dict.get`) do expose
        # one.
        with pytest.raises(ValueError, match="cannot read the signature"):
            _fit_parameter_count(range, None)

    def test_p0_still_gets_through_for_such_a_callable(self):
        from pyramids.base._timeseries import _fit_parameter_count

        assert _fit_parameter_count(range, [1.0, 2.0]) == 2


class TestMannKendallAxis:
    """`mann_kendall_axis` — per-element non-parametric trend test along an axis."""

    def test_strictly_increasing_series(self):
        """A strictly increasing series is a significant upward trend, tau == 1.

        Test scenario:
            [1,2,3,4,5] over axis 0 → tau == 1.0, direction == 1, S == 10, p < 0.05.
        """
        from scipy.stats import norm

        from pyramids.base._timeseries import mann_kendall_axis

        out = mann_kendall_axis(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), axis=0)
        tau, p, s, direction = out
        assert s == 10.0, f"S of 5 increasing points is 10, got {s}"
        assert tau == 1.0, f"tau of a strictly increasing series is 1.0, got {tau}"
        assert direction == 1.0, (
            f"a significant up-trend has direction +1, got {direction}"
        )
        var = 5 * 4 * 15 / 18
        p_expected = 2.0 * norm.sf((10 - 1) / np.sqrt(var))
        assert p == pytest.approx(p_expected, abs=1e-9), f"two-sided p mismatch: {p}"
        assert p < 0.05, f"the trend should be significant at 0.05, p={p}"

    def test_flat_series_is_no_trend(self):
        """A flat / all-tied series has tau 0, p 1, direction 0.

        Test scenario:
            [5,5,5,5] → S == 0, tau == 0.0, p == 1.0, direction == 0 (tie var → 0).
        """
        from pyramids.base._timeseries import mann_kendall_axis

        tau, p, s, direction = mann_kendall_axis(np.full(4, 5.0), axis=0)
        assert s == 0.0, f"a tied series has S == 0, got {s}"
        assert tau == 0.0, f"tau of a flat series is 0, got {tau}"
        assert p == 1.0, f"a flat series is not a trend, p == 1.0, got {p}"
        assert direction == 0.0, f"no significant trend → direction 0, got {direction}"

    def test_textbook_fixture_within_1e9(self):
        """Matches an independently computed S / Z / p within 1e-9.

        Test scenario:
            A mixed series with one tie; S, tie-corrected var, continuity-corrected
            Z and two-sided p reproduce the textbook formula to 1e-9.
        """
        from scipy.stats import norm

        from pyramids.base._timeseries import mann_kendall_axis

        series = np.array([1.0, 3.0, 2.0, 4.0, 4.0, 6.0])
        tau, p, s, direction = mann_kendall_axis(series, axis=0)
        # S by hand, Σ_{i<j} sign(x_j - x_i): 5 + 2 + 3 + 1 + 1 = 12 (one 0 at the 4,4 tie).
        assert s == 12.0, f"hand S is 12, got {s}"
        n = 6
        tie_term = 2 * 1 * (2 * 2 + 5)  # one tie group of size 2 (the two 4.0s)
        var = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
        z = (s - 1) / np.sqrt(var)
        assert p == pytest.approx(2.0 * norm.sf(abs(z)), abs=1e-9), f"p mismatch: {p}"

    def test_fewer_than_four_steps_is_nan(self):
        """A series with < 4 finite steps yields all-NaN bands.

        Test scenario:
            3 finite steps → tau/p/S/direction all NaN.
        """
        from pyramids.base._timeseries import mann_kendall_axis

        out = mann_kendall_axis(np.array([1.0, 2.0, 3.0]), axis=0)
        assert np.all(np.isnan(out)), f"< 4 steps must be all-NaN, got {out}"

    def test_sentinel_excluded_and_gappy_fallback(self):
        """A declared sentinel is excluded; a gappy column still resolves if >= 4 remain.

        Test scenario:
            A (6, 2) block: column 0 is clean increasing; column 1 has a -9999 sentinel
            and a NaN but keeps 4 increasing finite steps. Sentinel is not ranked as data.
        """
        from pyramids.base._timeseries import mann_kendall_axis

        block = np.array(
            [
                [1.0, 1.0],
                [2.0, -9999.0],
                [3.0, 2.0],
                [4.0, np.nan],
                [5.0, 3.0],
                [6.0, 4.0],
            ]
        )
        out = mann_kendall_axis(block, axis=0, nodata=-9999.0)
        assert out.shape == (4, 2), f"stack shape (4, cols), got {out.shape}"
        assert out[0, 0] == 1.0, "clean 6-point increasing column has tau 1"
        assert out[3, 0] == 1.0, "clean column is significant → direction +1"
        assert out[0, 1] == 1.0, "gappy but increasing column (4 valid) also tau 1"
        assert out[2, 1] == 6.0, "the 4 remaining increasing steps give S == 6"
        assert out[3, 1] == 0.0, "4 points are not significant at 0.05 → direction 0"


class TestHarmonicAxis:
    """`harmonic_axis` — per-element mean + linear + K-harmonic least-squares fit."""

    def test_single_harmonic_recovers_amplitude_and_phase(self):
        """A pure A·cos(2πt/period − φ) is recovered to 1e-6.

        Test scenario:
            73 ten-day steps over two years; amp_1 == A, phase_1 == φ, resid_sigma ~ 0.
        """
        from pyramids.base._timeseries import harmonic_axis

        period, amp, phase = 365.25, 3.0, 0.7
        t = np.arange(0.0, 2 * period, 10.0)
        y = amp * np.cos(2 * np.pi * t / period - phase)
        amp_1, phase_1, resid = harmonic_axis(y, t, n_harmonics=1, period=period)
        assert amp_1 == pytest.approx(amp, abs=1e-6), f"amplitude: {amp_1}"
        assert phase_1 == pytest.approx(phase, abs=1e-6), f"phase: {phase_1}"
        assert resid == pytest.approx(0.0, abs=1e-6), f"residual sigma: {resid}"

    def test_two_harmonics_recovered(self):
        """A sum of two harmonics recovers both amplitudes and phases.

        Test scenario:
            y = 2·cos(2πt/P − 0.4) + 1·cos(4πt/P − 1.1); band order amp_1, phase_1,
            amp_2, phase_2, resid_sigma.
        """
        from pyramids.base._timeseries import harmonic_axis

        period = 365.25
        t = np.arange(0.0, 3 * period, 5.0)
        y = 2.0 * np.cos(2 * np.pi * t / period - 0.4) + 1.0 * np.cos(
            4 * np.pi * t / period - 1.1
        )
        bands = harmonic_axis(y, t, n_harmonics=2, period=period)
        assert bands.shape == (5,), f"2K+1 == 5 bands, got {bands.shape}"
        assert bands[0] == pytest.approx(2.0, abs=1e-6), f"amp_1: {bands[0]}"
        assert bands[1] == pytest.approx(0.4, abs=1e-6), f"phase_1: {bands[1]}"
        assert bands[2] == pytest.approx(1.0, abs=1e-6), f"amp_2: {bands[2]}"
        assert bands[3] == pytest.approx(1.1, abs=1e-6), f"phase_2: {bands[3]}"

    def test_too_few_steps_is_nan(self):
        """A pixel with < 2*K+2 finite steps yields NaN bands.

        Test scenario:
            n_harmonics=2 needs 6 params; 5 finite steps → all-NaN.
        """
        from pyramids.base._timeseries import harmonic_axis

        out = harmonic_axis(np.arange(5.0), np.arange(5.0), n_harmonics=2, period=10.0)
        assert np.all(np.isnan(out)), f"5 steps < 6 params must be all-NaN, got {out}"

    def test_sentinel_excluded_gappy_column(self):
        """A declared sentinel is excluded; a gappy column still fits if enough remain.

        Test scenario:
            A (n,2) block; column 1 has a -9999 sentinel but keeps > 2K+2 finite steps and
            recovers the same amplitude as the clean column 0.
        """
        from pyramids.base._timeseries import harmonic_axis

        period = 50.0
        t = np.arange(0.0, 100.0, 2.0)
        clean = 4.0 * np.cos(2 * np.pi * t / period - 0.3)
        gappy = clean.copy()
        gappy[3] = -9999.0
        block = np.stack([clean, gappy], axis=1)
        out = harmonic_axis(block, t, n_harmonics=1, period=period, nodata=-9999.0)
        assert out.shape == (3, 2), f"(2K+1, cols) == (3, 2), got {out.shape}"
        assert out[0, 0] == pytest.approx(4.0, abs=1e-6), "clean amplitude"
        assert out[0, 1] == pytest.approx(4.0, abs=1e-6), (
            "gappy column recovers amplitude"
        )


class TestAnomalyAxis:
    """`anomaly_axis` — per-element anomaly / z-score vs a per-calendar-group climatology."""

    @staticmethod
    def _two_years_monthly():
        """24 month-start stamps over 2001-2002 and a base value per month (1..12)."""
        coord = np.arange("2001-01", "2003-01", dtype="datetime64[M]").astype(
            "datetime64[D]"
        )
        base = np.arange(1, 13, dtype="float64")
        return coord, base

    def test_zfalse_recovers_year_over_year_constant(self):
        """year-2 = year-1 + C → each month's anomaly is ±C/2, year-over-year difference C.

        Test scenario:
            Whole-record (2-year) monthly climatology; z=False. Every year-1 step is -C/2 and
            every year-2 step +C/2, so the recovered year-over-year change is C.
        """
        from pyramids.base._timeseries import anomaly_axis

        coord, base = self._two_years_monthly()
        values = np.concatenate([base, base + 7.0])
        out = anomaly_axis(values, coord, climatology="month", z=False)
        assert np.allclose(out[:12], -3.5), f"year-1 anomalies are -C/2, got {out[:12]}"
        assert np.allclose(out[12:], 3.5), f"year-2 anomalies are +C/2, got {out[12:]}"
        assert np.allclose(out[12:] - out[:12], 7.0), (
            "recovered year-over-year change is C"
        )

    def test_ztrue_two_sample_group_is_pm1(self):
        """A two-sample group gives z-scores ±1 regardless of the constant.

        Test scenario:
            Same construction, z=True; sigma per month is C/2, so year-1 == -1, year-2 == +1.
        """
        from pyramids.base._timeseries import anomaly_axis

        coord, base = self._two_years_monthly()
        out = anomaly_axis(np.concatenate([base, base + 7.0]), coord, z=True)
        assert np.allclose(out[:12], -1.0), f"year-1 z-scores are -1, got {out[:12]}"
        assert np.allclose(out[12:], 1.0), f"year-2 z-scores are +1, got {out[12:]}"

    def test_single_sample_and_constant_group_are_nan_under_z(self):
        """A group with < 2 valid, or zero spread, yields NaN under z=True.

        Test scenario:
            Month 1's year-2 step is a gap (one valid → NaN); month 2 is constant across both
            years (sigma 0 → NaN); the rest resolve.
        """
        from pyramids.base._timeseries import anomaly_axis

        coord, base = self._two_years_monthly()
        values = np.concatenate([base, base + 7.0])
        values[13] = base[1]  # month 2, year 2 equal to year 1 → sigma 0 for that group
        values[12] = np.nan  # month 1, year 2 missing → one valid in that group
        out = anomaly_axis(values, coord, z=True)
        assert np.isnan(out[0]), "single-sample month, year-1 step → NaN"
        assert np.isnan(out[12]), "single-sample month, year-2 step → NaN"
        assert np.isnan(out[1]), "constant month (sigma 0), year-1 step → NaN"
        assert np.isnan(out[13]), "constant month (sigma 0), year-2 step → NaN"
        assert out[2] == pytest.approx(-1.0), "a healthy 2-sample month still resolves"

    def test_doy_on_360_day_cftime_axis(self):
        """`climatology="doy"` groups a 360_day cftime axis by day-of-year.

        Test scenario:
            Two 360_day years at doy 16/166/346; year-2 = year-1 + 7 → each doy group's
            anomalies are ∓3.5, proving day-of-year grouping on a non-Gregorian calendar.
        """
        import cftime

        from pyramids.base._timeseries import anomaly_axis

        coord = np.array(
            [cftime.Datetime360Day(2001, m, 16) for m in (1, 6, 12)]
            + [cftime.Datetime360Day(2002, m, 16) for m in (1, 6, 12)],
            dtype=object,
        )
        values = np.array([10.0, 20.0, 30.0, 17.0, 27.0, 37.0])
        out = anomaly_axis(values, coord, climatology="doy", z=False)
        assert np.allclose(out[:3], -3.5), f"year-1 doy anomalies -3.5, got {out[:3]}"
        assert np.allclose(out[3:], 3.5), f"year-2 doy anomalies +3.5, got {out[3:]}"

    def test_gaps_stay_gaps(self):
        """A NaN input stays NaN in the output.

        Test scenario:
            One gap in an otherwise healthy group is left NaN.
        """
        from pyramids.base._timeseries import anomaly_axis

        coord, base = self._two_years_monthly()
        values = np.concatenate([base, base + 7.0])
        values[5] = np.nan
        out = anomaly_axis(values, coord, z=False)
        assert np.isnan(out[5]), "a gap stays a gap"


class TestTimeseriesStatsEdges:
    """Edge branches of the new per-pixel temporal kernels."""

    def test_mann_kendall_gappy_column_below_four_is_nan(self):
        """A gappy column left with < 4 finite steps is NaN while its neighbour resolves.

        Test scenario:
            A (6, 2) block; column 1 keeps only 3 finite steps (three gaps) → NaN bands.
        """
        from pyramids.base._timeseries import mann_kendall_axis

        block = np.array(
            [
                [1.0, 1.0],
                [2.0, np.nan],
                [3.0, np.nan],
                [4.0, np.nan],
                [5.0, 2.0],
                [6.0, 3.0],
            ]
        )
        out = mann_kendall_axis(block, axis=0)
        assert out[0, 0] == 1.0, "the 6-point column still resolves"
        assert np.all(np.isnan(out[:, 1])), (
            f"a 3-point column is all-NaN, got {out[:, 1]}"
        )

    def test_harmonic_n_harmonics_below_one_raises(self):
        """n_harmonics < 1 is rejected.

        Test scenario:
            n_harmonics=0 raises ValueError.
        """
        from pyramids.base._timeseries import harmonic_axis

        with pytest.raises(ValueError, match="n_harmonics must be >= 1"):
            harmonic_axis(np.arange(10.0), np.arange(10.0), n_harmonics=0)

    def test_harmonic_gappy_column_too_few_is_nan(self):
        """A gappy column with fewer than 2K+2 finite steps is NaN; its neighbour fits.

        Test scenario:
            n_harmonics=1 needs 4 params; column 1 keeps only 3 finite steps → NaN bands.
        """
        from pyramids.base._timeseries import harmonic_axis

        period = 20.0
        t = np.arange(0.0, 40.0, 2.0)
        clean = 2.0 * np.cos(2 * np.pi * t / period)
        gappy = clean.copy()
        gappy[3:20] = np.nan  # leave 3 finite steps
        block = np.stack([clean, gappy], axis=1)
        out = harmonic_axis(block, t, n_harmonics=1, period=period)
        assert out[0, 0] == pytest.approx(2.0, abs=1e-6), "clean column fits"
        assert np.all(np.isnan(out[:, 1])), (
            f"a 3-point column is all-NaN, got {out[:, 1]}"
        )

    def test_anomaly_doy_on_datetime64_axis(self):
        """`climatology="doy"` groups a datetime64 axis by day-of-year.

        Test scenario:
            Month-start datetime64 stamps over two years share a day-of-year per month across
            years; year-2 = year-1 + 6 → anomalies ∓3.
        """
        from pyramids.base._timeseries import anomaly_axis

        coord = np.arange("2001-01", "2003-01", dtype="datetime64[M]").astype(
            "datetime64[D]"
        )
        base = np.arange(1, 13, dtype="float64")
        out = anomaly_axis(
            np.concatenate([base, base + 6.0]), coord, climatology="doy", z=False
        )
        assert np.allclose(out[:12], -3.0), f"year-1 doy anomalies -3, got {out[:12]}"
        assert np.allclose(out[12:], 3.0), f"year-2 doy anomalies +3, got {out[12:]}"

    def test_anomaly_month_on_cftime_axis(self):
        """`climatology="month"` groups a 360_day cftime axis by calendar month.

        Test scenario:
            Two 360_day years, one stamp per month; year-2 = year-1 + 6 → monthly anomalies ∓3.
        """
        import cftime

        from pyramids.base._timeseries import anomaly_axis

        coord = np.array(
            [cftime.Datetime360Day(2001, m, 16) for m in range(1, 13)]
            + [cftime.Datetime360Day(2002, m, 16) for m in range(1, 13)],
            dtype=object,
        )
        base = np.arange(1, 13, dtype="float64")
        out = anomaly_axis(
            np.concatenate([base, base + 6.0]), coord, climatology="month", z=False
        )
        assert np.allclose(out[:12], -3.0), f"year-1 month anomalies -3, got {out[:12]}"
        assert np.allclose(out[12:], 3.0), f"year-2 month anomalies +3, got {out[12:]}"

    def test_climatology_unknown_raises(self):
        """An unknown climatology is rejected.

        Test scenario:
            climatology='week' raises ValueError.
        """
        from pyramids.base._timeseries import anomaly_axis

        coord = np.arange("2001-01", "2001-05", dtype="datetime64[M]")
        with pytest.raises(ValueError, match="climatology must be"):
            anomaly_axis(np.arange(4.0), coord, climatology="week")


class TestTheilSenAxis:
    """`theil_sen_axis` — median-of-pairwise-slopes, tested directly (not only via MK)."""

    def test_exact_slope(self):
        """A clean linear series recovers its exact slope.

        Test scenario:
            y = 3t + 5 over t = 0..4 → slope 3.0 (value-units per coord unit).
        """
        from pyramids.base._timeseries import theil_sen_axis

        t = np.arange(5.0)
        slope = theil_sen_axis(3.0 * t + 5.0, t, axis=0)
        assert slope == pytest.approx(3.0), f"slope should be 3.0, got {slope}"

    def test_fewer_than_two_finite_is_nan(self):
        """A column with fewer than two finite steps is NaN (no pair to take a slope from).

        Test scenario:
            One finite value amid NaN → NaN.
        """
        from pyramids.base._timeseries import theil_sen_axis

        slope = theil_sen_axis(np.array([np.nan, 5.0, np.nan]), np.arange(3.0), axis=0)
        assert np.isnan(slope), f"a single finite point gives NaN, got {slope}"

    def test_equal_coordinate_pairs_dropped(self):
        """Pairs sharing a coordinate (dx == 0) are dropped from the median.

        Test scenario:
            coord [0, 0, 2], y [10, 20, 14]: the (0,0) pair is dropped; median of the two
            remaining slopes (2 and -3) is -0.5.
        """
        from pyramids.base._timeseries import theil_sen_axis

        slope = theil_sen_axis(
            np.array([10.0, 20.0, 14.0]), np.array([0.0, 0.0, 2.0]), axis=0
        )
        assert slope == pytest.approx(-0.5), f"dx==0 pair dropped → -0.5, got {slope}"

    def test_sentinel_excluded(self):
        """A declared sentinel is excluded from the slope.

        Test scenario:
            y = 2t with a -9999 at t=1; the slope is still 2 from the remaining points.
        """
        from pyramids.base._timeseries import theil_sen_axis

        t = np.arange(5.0)
        y = 2.0 * t
        y[1] = -9999.0
        slope = theil_sen_axis(y, t, axis=0, nodata=-9999.0)
        assert slope == pytest.approx(2.0), (
            f"sentinel excluded → slope 2.0, got {slope}"
        )


class TestNumericCoordinateUnit:
    """`numeric_coordinate`'s `unit` argument (added for the days-scaled fitting kernels)."""

    def test_rejects_an_unknown_unit(self):
        """A unit other than seconds/days is refused rather than silently ignored."""
        with pytest.raises(ValueError, match="unit must be 'seconds' or 'days'"):
            numeric_coordinate([0.0, 1.0], unit="fortnights")

    def test_days_is_seconds_over_86400_for_a_datetime_axis(self):
        """A datetime axis in days is its seconds elapsed divided by 86400."""
        import numpy as np

        coord = np.array(
            ["2000-01-01", "2000-01-02", "2000-01-03"], dtype="datetime64[D]"
        )
        assert numeric_coordinate(coord, unit="days").tolist() == pytest.approx(
            [0.0, 1.0, 2.0]
        )
        assert numeric_coordinate(coord).tolist() == pytest.approx(
            [0.0, 86400.0, 172800.0]
        ), "default stays seconds"
