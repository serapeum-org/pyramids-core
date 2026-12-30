"""`interpolate_na` — fill the interior gaps along a dimension from the cells around them.

The expected values are frozen literals (#1798), committed once instead of recomputed by
xarray on every run. Each is checkable by hand: on the even axis `[0, 1, 2, 3]` the two gaps
sit between 1.0 and 7.0 and take the equal steps `3.0, 5.0`; on the uneven `[0, 1, 5, 6]` the
fill is `1 + t`, so the gaps at `t=1` and `t=5` become 2.0 and 6.0. That uneven axis is the
case that proves `use_coordinate` really measures distance, because measuring by position
instead gives `[1, 3, 5, 7]`.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase

# Extras-free since #1798 froze the expectations: `core` is what the bare-wheel job selects
# positively, so dropping `interop` without adding this would run these nowhere but the main
# matrix.
pytestmark = pytest.mark.core

GEO = GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326)
EVEN = [0.0, 1.0, 2.0, 3.0]
UNEVEN = [0.0, 1.0, 5.0, 6.0]
GAPPED = [1.0, np.nan, np.nan, 7.0]

#: Linear fill by coordinate distance. On `EVEN` the gaps between 1.0 and 7.0 take equal
#: steps; on `UNEVEN` the fill is `1 + t`, so `t=1` is 2.0 and `t=5` is 6.0.
LINEAR_EVEN = [1.0, 3.0, 5.0, 7.0]
LINEAR_UNEVEN = [1.0, 2.0, 6.0, 7.0]
#: Measuring by position ignores the coordinate, so `UNEVEN` fills the way `EVEN` does.
LINEAR_BY_POSITION = [1.0, 3.0, 5.0, 7.0]
#: `limit` caps how many consecutive gaps a run may fill, counted forward from the left, so a
#: limit of 1 fills the first gap of the two-gap run and leaves the second.
LIMIT_ONE = [1.0, 3.0, np.nan, 7.0]
LIMIT_TWO_OR_MORE = [1.0, 3.0, 5.0, 7.0]
#: `"nearest"` takes the closer neighbour: `t=1` is nearer `t=0` (1.0), `t=2` nearer `t=3` (7.0).
NEAREST_EVEN = [1.0, 1.0, 7.0, 7.0]
#: Only an interior gap has two sides to be placed between, so the edges keep their NaN.
LEADING_AND_TRAILING = [np.nan, 2.0, 3.0, 4.0, np.nan]


def _variable(values: list[float], stamps: list[float]) -> NetCDFBase:
    """A one-cell variable over `time`, its gaps left as NaN.

    Args:
        values: One value per step.
        stamps: The `time` coordinate values.

    Returns:
        NetCDFBase: The variable.
    """
    return NetCDFBase.from_array(
        np.array(values, dtype="float64").reshape(len(values), 1, 1),
        geo_ref=GEO,
        variable_name="t",
        no_data_value=None,
        dims=ExtraDimensions(name="time", values=stamps),
    ).get_variable("t")


def _read(result: NetCDFBase) -> list[float]:
    """A one-cell result's values as a flat list, its gaps as NaN.

    Args:
        result: The variable to read.

    Returns:
        list[float]: One value per step.
    """
    values = np.asarray(result.read_array(), dtype="float64").ravel()
    sentinel = result.no_data_value[0]
    if sentinel is not None and not np.isnan(sentinel):
        values = np.where(values == sentinel, np.nan, values)
    return values.tolist()


class TestTheFilledValues:
    """Each case fills the gaps with the values frozen at the top of this module."""

    @pytest.mark.parametrize(
        ("stamps", "expected"),
        [(EVEN, LINEAR_EVEN), (UNEVEN, LINEAR_UNEVEN)],
        ids=["even", "uneven"],
    )
    def test_the_default_linear_fill(self, stamps, expected):
        """An evenly and an unevenly spaced axis each fill by coordinate distance.

        Args:
            stamps: The `time` coordinates.
            expected: The frozen fill for those coordinates.
        """
        assert_allclose(
            _read(_variable(GAPPED, stamps).interpolate_na("time")),
            expected,
            equal_nan=True,
        )

    def test_the_uneven_axis_is_the_case_that_proves_the_coordinate_is_used(self):
        """Measuring by coordinate and by position give different answers, and both are pinned.

        Test scenario:
            On `[0, 1, 5, 6]` the two gaps sit right after the first value and right before
            the last, so the coordinate answer `[1, 2, 6, 7]` is nothing like the positional
            `[1, 3, 5, 7]`. Pinning both is what shows the distance is really measured.
        """
        by_coordinate = _read(_variable(GAPPED, UNEVEN).interpolate_na("time"))
        by_position = _read(
            _variable(GAPPED, UNEVEN).interpolate_na("time", use_coordinate=False)
        )
        assert by_coordinate != by_position, (
            f"the coordinate and positional fills must differ on an uneven axis, "
            f"both gave {by_coordinate}"
        )
        assert_allclose(by_coordinate, LINEAR_UNEVEN, equal_nan=True)
        assert_allclose(by_position, LINEAR_BY_POSITION, equal_nan=True)

    @pytest.mark.parametrize(
        ("limit", "expected"),
        [(1, LIMIT_ONE), (2, LIMIT_TWO_OR_MORE), (3, LIMIT_TWO_OR_MORE)],
    )
    def test_the_limit(self, limit, expected):
        """A run longer than the limit keeps the gaps beyond it.

        Args:
            limit: How many consecutive gaps a run may fill.
            expected: The frozen fill for that limit.
        """
        assert_allclose(
            _read(_variable(GAPPED, EVEN).interpolate_na("time", limit=limit)),
            expected,
            equal_nan=True,
        )

    def test_the_nearest_method(self):
        """`"nearest"` takes the closer neighbour."""
        assert_allclose(
            _read(_variable(GAPPED, EVEN).interpolate_na("time", "nearest")),
            NEAREST_EVEN,
            equal_nan=True,
        )

    def test_the_leading_and_trailing_gaps_are_left_alone(self):
        """Only an interior gap has two sides to be placed between."""
        values = [np.nan, 2.0, np.nan, 4.0, np.nan]
        stamps = [0.0, 1.0, 2.0, 3.0, 4.0]
        assert_allclose(
            _read(_variable(values, stamps).interpolate_na("time")),
            LEADING_AND_TRAILING,
            equal_nan=True,
        )

    def test_a_column_without_gaps_is_unchanged(self):
        """Nothing is missing, so nothing is interpolated."""
        values = [1.0, 2.0, 3.0, 4.0]
        assert_allclose(_read(_variable(values, EVEN).interpolate_na("time")), values)


class TestTheGrid:
    """Interpolating changes values, never the layout."""

    def test_the_dimension_keeps_its_length_and_stamps(self):
        """A filled gap is still a step, so nothing is dropped."""
        result = _variable(GAPPED, UNEVEN).interpolate_na("time")
        assert result.band_count == 4
        assert result._band_dim_values_map["time"] == UNEVEN

    def test_a_declared_sentinel_marks_what_could_not_be_reached(self):
        """A band declaring a sentinel keeps it, and the unreachable edges hold it."""
        values = np.array([np.nan, 2.0, np.nan, 4.0], dtype="float64")
        variable = NetCDFBase.from_array(
            np.where(np.isnan(values), -9999.0, values).reshape(4, 1, 1),
            geo_ref=GEO,
            variable_name="t",
            no_data_value=-9999.0,
            dims=ExtraDimensions(name="time", values=EVEN),
        ).get_variable("t")
        result = variable.interpolate_na("time")
        assert result.no_data_value[0] == pytest.approx(-9999.0)
        assert_allclose(_read(result), [np.nan, 2.0, 3.0, 4.0], equal_nan=True)

    def test_a_two_dimensional_grid_is_interpolated_cell_by_cell(self):
        """Every cell of the grid gets its own interpolation along the dimension."""
        values = np.array(
            [[[1.0, 10.0]], [[np.nan, np.nan]], [[3.0, 30.0]]], dtype="float64"
        )
        variable = NetCDFBase.from_array(
            values,
            geo_ref=GEO,
            variable_name="t",
            no_data_value=None,
            dims=ExtraDimensions(name="time", values=[0.0, 1.0, 2.0]),
        ).get_variable("t")
        read = np.asarray(variable.interpolate_na("time").read_array(), dtype="float64")
        assert_allclose(read[1].ravel(), [2.0, 20.0])


class TestRefusals:
    """The arguments are checked before anything is read."""

    def test_an_unknown_method(self):
        """Only the implemented interpolations are accepted (`cubic` now is; `spline` is not)."""
        variable = _variable(GAPPED, EVEN)
        with pytest.raises(ValueError, match="method="):
            variable.interpolate_na("time", "spline")

    @pytest.mark.parametrize("limit", [0, -1])
    def test_a_limit_below_one(self, limit):
        """A limit of zero would fill nothing, which is not what the caller meant.

        Args:
            limit: The refused limit.
        """
        variable = _variable(GAPPED, EVEN)
        with pytest.raises(ValueError, match="at least 1"):
            variable.interpolate_na("time", limit=limit)

    def test_a_fractional_limit(self):
        """A limit counts steps, so it is an integer."""
        variable = _variable(GAPPED, EVEN)
        with pytest.raises(TypeError):
            variable.interpolate_na("time", limit=1.5)

    def test_a_dimension_the_variable_lacks(self):
        """The dimension has to be one of the variable's own."""
        variable = _variable(GAPPED, EVEN)
        with pytest.raises(ValueError, match="does not match any band dimension"):
            variable.interpolate_na("level")

    def test_a_boolean_limit_is_refused(self):
        """`True` is an `int` in Python and would quietly mean a limit of one step."""
        variable = _variable(GAPPED, EVEN)
        with pytest.raises(TypeError, match=r"^interpolate_na\(\) needs an integer"):
            variable.interpolate_na("time", limit=True)

    def test_text_stamps_cannot_be_measured_along(self):
        """A distance between two labels is not defined, so the default is refused.

        Test scenario:
            `use_coordinate=True` is the default and asks for the distance between two
            stamps. Text stamps have none, and falling back to position silently would
            answer a different interpolation than the one that was asked for.
        """
        variable = _variable(GAPPED, EVEN)
        variable._band_axes = variable._band_axes.labelled(
            {"time": ["a", "b", "c", "d"]}
        )
        with pytest.raises(
            ValueError, match="cannot measure distance along 'time'"
        ) as raised:
            variable.interpolate_na("time")
        assert "use_coordinate=False" in str(raised.value), (
            f"the refusal must name the way through, got: {raised.value}"
        )


class TestTheReceivers:
    """Both receivers answer, and they agree."""

    @staticmethod
    def _container() -> NetCDFBase:
        """A container holding one gridded variable over `time`.

        Returns:
            NetCDFBase: The container.
        """
        return NetCDFBase.from_array(
            np.array(GAPPED, dtype="float64").reshape(4, 1, 1),
            geo_ref=GEO,
            variable_name="t",
            no_data_value=None,
            dims=ExtraDimensions(name="time", values=UNEVEN),
        )

    def test_a_container_answers_a_container(self):
        """The container receiver interpolates every variable that has the dimension."""
        result = self._container().interpolate_na("time")
        assert "t" in result.variable_names

    def test_both_receivers_agree(self):
        """A variable taken from the result holds what interpolating the variable holds."""
        container = self._container()
        assert_allclose(
            _read(container.interpolate_na("time").get_variable("t")),
            _read(container.get_variable("t").interpolate_na("time")),
            equal_nan=True,
        )


class TestSplineMethods:
    """NC3 — the scipy spline kinds `interpolate_na` now offers beyond linear/nearest."""

    def test_cubic_recovers_a_quadratic(self):
        # y = x**2 with the x=2 step a gap; a cubic (which contains the quadratic) through the
        # four valid points recovers 4.0, where a two-point linear fill would give 6.5.
        var = _variable([0.0, 1.0, np.nan, 9.0, 16.0], [0.0, 1.0, 2.0, 3.0, 4.0])
        assert _read(var.interpolate_na("time", method="cubic"))[2] == pytest.approx(
            4.0
        )

    def test_spline_kinds_accepted(self):
        var = _variable(GAPPED, EVEN)
        for method in ("slinear", "quadratic", "cubic"):
            var.interpolate_na("time", method=method)

    def test_unknown_method_rejected(self):
        var = _variable(GAPPED, EVEN)
        with pytest.raises(ValueError, match="interpolate_na"):
            var.interpolate_na("time", method="bogus")
