"""The value methods the mesh took from the raster, held to the raster's own answers (#1923).

Every comparison builds a one-row raster and the row of square faces covering the same cells,
so a mesh result that drifts from `Dataset`'s fails here rather than in a user's script.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base._errors import AlignmentError
from tests.netcdf.ugrid.conftest import make_raster_row, make_square_row

pytestmark = pytest.mark.core

GAP = -9999.0
VALUES = [1.0, 2.0, 3.0, GAP]


def _mesh_values(mesh, name="depth"):
    """A variable's values with its declared gap as NaN."""
    return mesh.analysis.masked_values(name)


def _raster_values(raster):
    """A one-row raster's values with its declared gap as NaN."""
    values = np.asarray(raster.io.read_array(), dtype="float64").ravel()
    declared = raster.no_data_value[0]
    if declared is not None:
        values[values == declared] = np.nan
    return values


class TestTheMeshAgreesWithTheRaster:
    """The same call on the same cells gives the same values and the same gaps."""

    @pytest.mark.parametrize(
        ("call", "expected"),
        [
            (lambda ds: ds.analysis.fill_domain(7.0), [7.0, 7.0, 7.0, np.nan]),
            (
                lambda ds: ds.analysis.percentile_stretch(0, 50),
                [0.0, 1.0, 1.0, np.nan],
            ),
        ],
        ids=["fill_domain", "percentile_stretch"],
    )
    def test_a_method_that_returns_a_dataset(self, call, expected):
        mesh = _mesh_values(call(make_square_row(VALUES)))
        np.testing.assert_allclose(mesh, expected)
        np.testing.assert_allclose(mesh, _raster_values(call(make_raster_row(VALUES))))

    def test_match_histogram(self):
        reference = [10.0, 20.0, 30.0, 40.0]
        mesh = make_square_row(VALUES).analysis.match_histogram(
            make_square_row(reference)
        )
        raster = make_raster_row(VALUES).analysis.match_histogram(
            make_raster_row(reference)
        )
        np.testing.assert_allclose(_mesh_values(mesh), [10.0, 25.0, 40.0, np.nan])
        np.testing.assert_allclose(_mesh_values(mesh), _raster_values(raster))

    def test_normalize(self):
        mesh = make_square_row(VALUES).analysis.normalize()
        np.testing.assert_allclose(mesh, [0.0, 0.5, 1.0, np.nan])
        np.testing.assert_allclose(
            mesh, make_raster_row(VALUES).analysis.normalize().ravel()
        )

    def test_data_extent(self):
        extent = make_square_row(VALUES).analysis.data_extent()
        assert extent.tolist() == [0.0, 0.0, 3.0, 1.0]
        assert (
            extent.tolist() == make_raster_row(VALUES).analysis.data_extent().tolist()
        )

    def test_data_extent_needs_one_value_per_face(self):
        steps = make_square_row([[1.0], [2.0]])
        with pytest.raises(ValueError, match="one value per face"):
            steps.analysis.data_extent()
        nodes = make_square_row([1.0] * 6, location="node", n=2)
        with pytest.raises(ValueError, match="on the nodes"):
            nodes.analysis.data_extent()

    def test_data_extent_of_nothing(self):
        assert make_square_row([GAP, GAP]).analysis.data_extent() is None
        assert make_raster_row([GAP, GAP]).analysis.data_extent() is None


class TestTheSourceIsLeftAlone:
    """Each method derives a new mesh; the one it was called on keeps its values."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda a: a.fill_domain(7.0),
            lambda a: a.percentile_stretch(),
            lambda a: a.normalize(),
            lambda a: a.calc("A * 2"),
        ],
        ids=["fill_domain", "percentile_stretch", "normalize", "calc"],
    )
    def test_values_are_unchanged(self, call):
        mesh = make_square_row(VALUES)
        call(mesh.analysis)
        assert mesh["depth"].data.tolist() == VALUES


class TestFillDomain:
    """`fill_domain` keeps an integer type only when the value fits it."""

    @pytest.mark.parametrize(("value", "kind"), [(7, "i"), (7.5, "f")])
    def test_the_type_widens_only_when_it_must(self, value, kind):
        mesh = make_square_row([1.0, 2.0])
        whole = mesh.analysis.astype("int32")
        filled = whole.analysis.fill_domain(value)["depth"].data
        assert filled.dtype.kind == kind
        assert filled.tolist() == [value, value]


class TestRescalingRefusals:
    """A rescale with nothing to measure says so."""

    def test_a_constant_variable_has_no_range(self):
        mesh = make_square_row([4.0, 4.0])
        with pytest.raises(ValueError, match="degenerate stretch"):
            mesh.analysis.percentile_stretch()
        with pytest.raises(ValueError, match="range to remap"):
            mesh.analysis.match_histogram(make_square_row([1.0, 2.0]))
        assert mesh.analysis.normalize().tolist() == [0.0, 0.0]

    def test_no_data_at_all(self):
        mesh = make_square_row([GAP, GAP])
        with pytest.raises(ValueError, match="finite samples"):
            mesh.analysis.percentile_stretch()
        with pytest.raises(ValueError, match="finite samples"):
            mesh.analysis.match_histogram(make_square_row([1.0, 2.0]))
        assert np.isnan(mesh.analysis.normalize()).all()

    @pytest.mark.parametrize("bounds", [(50, 50), (-1, 50), (50, 101)])
    def test_percentiles_out_of_order(self, bounds):
        mesh = make_square_row(VALUES)
        with pytest.raises(ValueError, match="lower < upper"):
            mesh.analysis.percentile_stretch(*bounds)

    def test_match_histogram_arguments(self):
        mesh = make_square_row(VALUES)
        with pytest.raises(ValueError, match="bins must be"):
            mesh.analysis.match_histogram(mesh, bins=0)
        with pytest.raises(TypeError, match="expected another MeshDataset"):
            mesh.analysis.match_histogram(np.ones(4))


class TestCalc:
    """`calc` evaluates one expression over the same variable of several meshes."""

    def test_two_meshes(self):
        mesh = make_square_row(VALUES)
        result = mesh.analysis.calc("A*2+B", mesh)
        np.testing.assert_allclose(_mesh_values(result), [3.0, 6.0, 9.0, np.nan])

    def test_a_gap_in_either_operand_stays_a_gap(self):
        result = make_square_row(VALUES).analysis.calc(
            "A + B", make_square_row([GAP, 1.0, 1.0, 1.0])
        )
        np.testing.assert_allclose(_mesh_values(result), [np.nan, 3.0, 4.0, np.nan])

    def test_a_comparison_flags_and_keeps_the_gap(self):
        result = make_square_row(VALUES).analysis.calc("A > 1")
        np.testing.assert_allclose(_mesh_values(result), [0.0, 1.0, 1.0, np.nan])

    def test_a_scalar_expression_fills_the_domain(self):
        result = make_square_row(VALUES).analysis.calc("1")
        np.testing.assert_allclose(_mesh_values(result), [1.0, 1.0, 1.0, np.nan])

    def test_dtype(self):
        whole = make_square_row([1.0, 2.0]).analysis.calc("A * 2", dtype="int32")
        assert whole["depth"].data.dtype == np.int32
        assert whole["depth"].data.tolist() == [2, 4]
        gappy = make_square_row(VALUES)
        with pytest.raises(ValueError, match=r"calc: .*no_data_value=.* on the result"):
            gappy.analysis.calc("A * 2", dtype="int32")

    @pytest.mark.parametrize("expr", ["A / A", "1 / A", "np.log10(A - 1)"])
    def test_a_gap_the_expression_makes(self, expr):
        """The inputs have none, so the values computed have to be looked at."""
        whole = make_square_row([0.0, 1.0, 4.0])
        with np.errstate(all="ignore"):
            with pytest.raises(ValueError, match="calc: the result has gaps"):
                whole.analysis.calc(expr, dtype="int32")
            narrow = whole.analysis.calc(expr, dtype="float32")["depth"]
            wide = whole.analysis.calc(expr)["depth"]
        np.testing.assert_allclose(narrow.data, wide.data)
        assert np.isnan(narrow.nodata), "its gaps are NaN, so it says so"

    def test_what_it_refuses(self):
        mesh = make_square_row(VALUES)
        with pytest.raises(TypeError, match="expected another MeshDataset"):
            mesh.analysis.calc("A + B", np.ones(4))
        with pytest.raises(AlignmentError):
            mesh.analysis.calc("A + B", make_square_row(VALUES, x0=5.0))
        with pytest.raises(ValueError, match="at most 26"):
            mesh.analysis.calc("A", *[mesh] * 26)
        with pytest.raises(ValueError):
            mesh.analysis.calc("__import__('os')")
