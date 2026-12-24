"""Tests for MeshDataset.analysis.domain_area and count_domain_cells."""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base._errors import CRSError
from tests.netcdf.ugrid.conftest import make_raster_row, make_square_row
from tests.netcdf.ugrid.conftest import make_two_triangle_ds as _make_ds

pytestmark = pytest.mark.core


class TestDomainArea:
    def test_positive(self):
        ds = _make_ds()
        assert ds.analysis.domain_area() > 0.0

    def test_matches_face_areas_sum(self):
        ds = _make_ds()
        expected = float(ds.mesh.face_areas.sum())
        assert ds.analysis.domain_area() == pytest.approx(expected)


class TestCountDomainCells:
    def test_counts_all_faces(self):
        ds = _make_ds()
        assert ds.analysis.count_domain_cells() == 2

    def test_counts_active_faces(self):
        ds = _make_ds()
        ds["depth"].active = np.array([True, False])
        assert ds.analysis.count_domain_cells("depth") == 1

    def test_no_mask_counts_all(self):
        ds = _make_ds()
        assert ds.analysis.count_domain_cells("depth") == 2


class TestTheFacesThatHoldData:
    """Naming a variable measures its data, as the raster pair does (#1921)."""

    def test_agrees_with_the_raster_on_the_same_cells(self):
        raster = make_raster_row([5.0, -9999.0])
        mesh = make_square_row([5.0, -9999.0])
        assert (
            mesh.analysis.count_domain_cells("depth")
            == raster.analysis.count_domain_cells()
            == 1
        )
        assert mesh.analysis.domain_area("depth", unit="m2") == pytest.approx(
            raster.analysis.domain_area()
        )

    def test_no_variable_still_measures_the_whole_mesh(self):
        mesh = make_square_row([5.0, -9999.0])
        assert mesh.analysis.count_domain_cells() == 2
        assert mesh.analysis.domain_area() == 2.0

    def test_a_dry_face_is_left_out(self):
        mesh = make_square_row([5.0, 7.0])
        mesh["depth"].active = np.array([True, False])
        assert mesh.analysis.count_domain_cells("depth") == 1
        assert mesh.analysis.domain_area("depth") == 1.0

    def test_time_index_picks_the_step_and_defaults_to_the_last(self):
        temporal = make_square_row([[1.0, 2.0], [np.nan, 4.0]])
        assert temporal.analysis.count_domain_cells("depth") == 1
        assert temporal.analysis.count_domain_cells("depth", time_index=0) == 2
        assert temporal.analysis.domain_area("depth", time_index=0) == 2.0

    @pytest.mark.parametrize("method", ["count_domain_cells", "domain_area"])
    def test_a_node_variable_is_refused(self, method):
        mesh = make_square_row([1.0] * 6, location="node", n=2)
        with pytest.raises(ValueError, match="located on the nodes"):
            getattr(mesh.analysis, method)("depth")


class TestDomainAreaUnits:
    """`unit` asks for ground area; without it the mesh's own units stay (#1921)."""

    def test_projected_units(self):
        mesh = make_square_row([5.0, 7.0])
        assert mesh.analysis.domain_area(unit="km2") == pytest.approx(2e-06)

    def test_a_foot_based_crs_is_converted(self):
        mesh = make_square_row([5.0], epsg=2263)
        assert mesh.analysis.domain_area(unit="m2") == pytest.approx((1200 / 3937) ** 2)

    def test_geographic_degrees_become_ground_area(self):
        mesh = make_square_row([5.0, 7.0], epsg=4326)
        assert mesh.analysis.domain_area() == 2.0
        assert mesh.analysis.domain_area(unit="m2") == pytest.approx(
            24617556722.94, rel=1e-9
        )
        assert mesh.analysis.domain_area("depth", unit="km2") == pytest.approx(
            24617.55672294, rel=1e-9
        )

    def test_an_unknown_unit_is_refused(self):
        mesh = make_square_row([5.0])
        with pytest.raises(ValueError, match="unknown area unit"):
            mesh.analysis.domain_area(unit="acre")

    def test_ground_area_needs_a_crs(self):
        mesh = make_square_row([5.0])
        mesh._crs_wkt = mesh._cached_crs = None
        with pytest.raises(CRSError, match="needs a CRS"):
            mesh.analysis.domain_area(unit="m2")
