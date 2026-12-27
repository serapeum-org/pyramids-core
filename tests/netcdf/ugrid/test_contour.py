"""Tests for MeshDataset.contour."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from pyproj import CRS

os.environ.setdefault("MPLBACKEND", "Agg")

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.netcdf.ugrid.analysis import contour_lines
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.models import MeshVariable
from tests.netcdf.ugrid.conftest import _square_mesh
from tests.netcdf.ugrid.conftest import make_square_ds as _make_ds

pytestmark = [pytest.mark.core, pytest.mark.plot]


class TestContour:
    def test_returns_geodataframe(self):
        ds = _make_ds()
        gdf = ds.vector.contour(fixed_levels=3)
        assert hasattr(gdf, "geometry")
        assert "level" in gdf.columns

    def test_explicit_levels(self):
        ds = _make_ds()
        gdf = ds.vector.contour(fixed_levels=[1.5, 2.5, 3.5])
        assert hasattr(gdf, "geometry")

    def test_default_levels(self):
        """Contour with levels=None falls back to 10 levels.

        Test scenario:
            Calling contour() without specifying levels uses the
            default (10), producing a valid GeoDataFrame.
        """
        ds = _make_ds()
        gdf = ds.vector.contour()
        assert hasattr(gdf, "geometry"), (
            "Default-levels contour should return a GeoDataFrame"
        )

    def test_node_location_contour(self):
        """Contour with a node-located variable bypasses face-to-node averaging.

        Test scenario:
            A node-located variable passed to contour_lines with
            location='node' uses the values directly.
        """
        mesh = _square_mesh()
        node_values = np.array([1.0, 2.0, 3.0, 4.0, 2.5])
        gdf = contour_lines(mesh, node_values, levels=3, location="node")
        assert hasattr(gdf, "geometry"), (
            "Node-location contour should return a GeoDataFrame"
        )

    def test_crs_propagated_to_geodataframe(self):
        """Contour output GeoDataFrame carries the mesh CRS."""
        ds = _make_ds()
        ds.spatial.set_crs(epsg=4326)
        gdf = ds.vector.contour(fixed_levels=3)
        assert gdf.crs is not None
        assert CRS(gdf.crs).to_epsg() == 4326

    def test_temporal_data_raises(self):
        """contour must reject temporal (2-D) data."""
        temporal_values = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        var = MeshVariable(
            name="elevation",
            location="face",
            mesh_name="mesh2d",
            shape=temporal_values.shape,
            _data=temporal_values,
        )
        ds = MeshDataset(
            mesh=_square_mesh(),
            data_variables={"elevation": var},
            global_attributes={},
        )
        with pytest.raises(ValueError, match="temporal"):
            ds.vector.contour(fixed_levels=3)


@pytest.mark.parametrize("polygonize", [False, True], ids=["lines", "bands"])
class TestContourDrawsNothing:
    """The export computes geometry, so it needs no window and no plotting layer (#2056)."""

    def test_it_opens_no_figure(self, monkeypatch, polygonize):
        """`plt.figure` is what opens a window under an interactive backend.

        The suite runs under Agg, where a figure that is opened and closed again leaves no trace.
        """

        def refuse(*args, **kwargs):
            raise AssertionError("the export opened a pyplot figure")

        # By path: an import at the top would stop the jobs without matplotlib at collection.
        monkeypatch.setattr("matplotlib.pyplot.figure", refuse)
        assert len(_make_ds().vector.contour(3, polygonize=polygonize))

    def test_it_runs_without_cleopatra(self, monkeypatch, polygonize):
        monkeypatch.setitem(sys.modules, "cleopatra", None)
        assert len(_make_ds().vector.contour(3, polygonize=polygonize))

    def test_a_missing_matplotlib_is_named(self, monkeypatch, polygonize):
        monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
        dataset = _make_ds()
        with pytest.raises(OptionalPackageDoesNotExist, match="matplotlib"):
            dataset.vector.contour(3, polygonize=polygonize)
