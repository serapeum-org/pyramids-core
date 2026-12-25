"""The declared no-data value is a gap to every mesh method, never a measurement (#1923).

Each case runs on `[1, 2, 3, gap, 5]`. A method that reads the stored `-9999.0` as a value either
hands it back or averages it into its neighbours, so no result may hold anything below zero.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.netcdf.ugrid.conftest import make_raster_row, make_square_row

pytestmark = pytest.mark.core

GAP = -9999.0
VALUES = [1.0, 2.0, 3.0, GAP, 5.0]


def _grid_values(raster):
    """A raster's values with its declared no-data as NaN."""
    values = np.asarray(raster.io.read_array(), dtype="float64")
    return np.where(values == raster.no_data_value[0], np.nan, values).ravel()


def _target():
    """A mesh with the same faces to regrid onto."""
    return make_square_row([0.0] * 5)


_CASES = {
    "sample_line": lambda m: m.analysis.sample_line([(0, 0.5), (5, 0.5)])[1],
    "sample_random": lambda m: m.analysis.sample_random(200, seed=0)[2],
    "fill_na_spatial": lambda m: m.analysis.fill_na_spatial()["depth"].data,
    "laplace_interpolate": lambda m: m.analysis.laplace_interpolate()["depth"].data,
    "to_location": lambda m: m.analysis.to_location("node")["depth"].data,
    "regrid": lambda m: m.spatial.regrid(_target())["depth"].data,
    "polygonize": lambda m: m.vector.polygonize()["value"],
    "to_geodataframe": lambda m: m.vector.to_geodataframe("depth")["depth"],
    "to_dataset": lambda m: _grid_values(m.io.to_dataset("depth", 1.0)),
    "to_dataset_linear": lambda m: _grid_values(
        # On the nodes: the centres of one row of faces lie on a line, which has no triangles.
        make_square_row(
            [1.0, 2.0, 3.0, GAP, 5.0, 4.0], location="node", n=2
        ).io.to_dataset("depth", 0.25, method="linear")
    ),
    "rasterize_like": lambda m: _grid_values(
        m.io.rasterize_like(make_raster_row([0.0] * 5))
    ),
    "rasterize_like_idw": lambda m: _grid_values(
        m.io.rasterize_like(make_raster_row([0.0] * 5), method="idw")
    ),
}


@pytest.mark.parametrize("case", _CASES)
def test_the_sentinel_never_reaches_the_answer(case):
    """Every value answered lies in the range of the real data."""
    answered = np.asarray(_CASES[case](make_square_row(VALUES)), dtype="float64")
    held = answered[np.isfinite(answered)]
    assert held.size, "the case must answer something for this to mean anything"
    assert held.min() >= 1.0, held
    assert held.max() <= 5.0, held


class TestTheGapIsWhereItWas:
    """Leaving the gap out must not move it or drop its neighbours."""

    def test_along_a_line(self):
        _, values, faces = make_square_row(VALUES).analysis.sample_line(
            [(0, 0.5), (5, 0.5)]
        )
        np.testing.assert_array_equal(values, [1.0, 2.0, 3.0, np.nan, 5.0])
        assert faces.tolist() == [0, 1, 2, 3, 4]

    @pytest.mark.parametrize("method", ["nearest", "idw"])
    def test_on_a_grid(self, method):
        grid = make_square_row(VALUES).io.rasterize_like(
            make_raster_row([0.0] * 5), method=method
        )
        np.testing.assert_allclose(_grid_values(grid), [1.0, 2.0, 3.0, np.nan, 5.0])

    def test_idw_skips_a_gap_between_its_neighbours(self):
        """A cell nearest to data averages the data around it and ignores the gap."""
        grid = make_square_row(VALUES).io.rasterize_like(
            make_raster_row([0.0] * 10, size=0.5), method="idw"
        )
        values = _grid_values(grid)
        assert np.isnan(values[6:8]).all()
        assert np.isfinite(np.delete(values, [6, 7])).all()

    def test_filling_uses_the_nearest_value(self):
        filled = make_square_row(VALUES).analysis.fill_na_spatial()["depth"].data
        assert filled[3] in (3.0, 5.0)

    def test_a_whole_number_variable_without_gaps_keeps_its_type(self):
        mesh = make_square_row([1.0, 2.0]).analysis.astype("int32")
        _, values, _ = mesh.analysis.sample_line([(0, 0.5), (2, 0.5)])
        assert values.dtype == np.int32
