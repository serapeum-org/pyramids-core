"""Tests for MeshDataset.analysis.domain_area and count_domain_cells."""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base._errors import CRSError
from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf.ugrid import MeshDataset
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


def _squares(values, *, epsg=32631, location="face"):
    """A row of unit squares holding `values`, with `-9999.0` declared as the gap."""
    n = 2 if location == "node" else len(values)
    line = np.arange(n + 1.0)
    mesh = MeshDataset.from_arrays(
        node_x=np.tile(line, 2),
        node_y=np.repeat([0.0, 1.0], n + 1),
        face_node_connectivity=np.array(
            [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)]
        ),
        data={"depth": np.array(values, dtype="float64")},
        data_locations={"depth": location},
        epsg=epsg,
    )
    mesh["depth"].nodata = -9999.0
    return mesh


class TestTheFacesThatHoldData:
    """Naming a variable measures its data, as the raster pair does (#1921)."""

    def test_agrees_with_the_raster_on_the_same_cells(self):
        raster = Dataset.from_array(
            np.array([[5.0, -9999.0]], "float32"),
            no_data_value=-9999.0,
            geo_ref=GeoReference(top_left_corner=(0.0, 1.0), cell_size=1.0, epsg=32631),
        )
        mesh = _squares([5.0, -9999.0])
        assert (
            mesh.analysis.count_domain_cells("depth")
            == raster.analysis.count_domain_cells()
            == 1
        )
        assert mesh.analysis.domain_area("depth", unit="m2") == pytest.approx(
            raster.analysis.domain_area()
        )

    def test_no_variable_still_measures_the_whole_mesh(self):
        mesh = _squares([5.0, -9999.0])
        assert mesh.analysis.count_domain_cells() == 2
        assert mesh.analysis.domain_area() == 2.0

    def test_a_dry_face_is_left_out(self):
        mesh = _squares([5.0, 7.0])
        mesh["depth"].active = np.array([True, False])
        assert mesh.analysis.count_domain_cells("depth") == 1
        assert mesh.analysis.domain_area("depth") == 1.0

    def test_time_index_picks_the_step_and_defaults_to_the_last(self):
        mesh = _squares([5.0, 7.0])
        temporal = MeshDataset.from_arrays(
            node_x=mesh.mesh.node_x,
            node_y=mesh.mesh.node_y,
            face_node_connectivity=mesh.mesh.face_node_connectivity.data,
            data={"depth": np.array([[1.0, 2.0], [np.nan, 4.0]])},
            data_locations={"depth": "face"},
            epsg=32631,
        )
        assert temporal.analysis.count_domain_cells("depth") == 1
        assert temporal.analysis.count_domain_cells("depth", time_index=0) == 2
        assert temporal.analysis.domain_area("depth", time_index=0) == 2.0

    @pytest.mark.parametrize("method", ["count_domain_cells", "domain_area"])
    def test_a_node_variable_is_refused(self, method):
        mesh = _squares([1.0] * 6, location="node")
        with pytest.raises(ValueError, match="located on the nodes"):
            getattr(mesh.analysis, method)("depth")


class TestDomainAreaUnits:
    """`unit` asks for ground area; without it the mesh's own units stay (#1921)."""

    def test_projected_units(self):
        mesh = _squares([5.0, 7.0])
        assert mesh.analysis.domain_area(unit="km2") == pytest.approx(2e-06)

    def test_a_foot_based_crs_is_converted(self):
        mesh = _squares([5.0], epsg=2263)
        assert mesh.analysis.domain_area(unit="m2") == pytest.approx((1200 / 3937) ** 2)

    def test_geographic_degrees_become_ground_area(self):
        mesh = _squares([5.0, 7.0], epsg=4326)
        assert mesh.analysis.domain_area() == 2.0
        assert mesh.analysis.domain_area(unit="m2") == pytest.approx(
            24617556722.94, rel=1e-9
        )
        assert mesh.analysis.domain_area("depth", unit="km2") == pytest.approx(
            24617.55672294, rel=1e-9
        )

    def test_an_unknown_unit_is_refused(self):
        with pytest.raises(ValueError, match="unknown area unit"):
            _squares([5.0]).analysis.domain_area(unit="acre")

    def test_ground_area_needs_a_crs(self):
        mesh = _squares([5.0])
        mesh._crs_wkt = mesh._cached_crs = None
        with pytest.raises(CRSError, match="needs a CRS"):
            mesh.analysis.domain_area(unit="m2")
