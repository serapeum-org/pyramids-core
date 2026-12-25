"""The options the mesh methods share with the raster ones, held to the raster's answers (#1923)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from geopandas import GeoDataFrame
from shapely.geometry import LineString, Point, box

from pyramids.errors import NoDataCollisionWarning
from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid.connectivity import Connectivity
from tests.netcdf.ugrid.conftest import (
    make_raster_grid,
    make_raster_row,
    make_square_grid,
    make_square_row,
    make_two_triangle_ds,
)

pytestmark = pytest.mark.core

GAP = -9999.0
VALUES = [1.0, 2.0, 3.0, GAP]


class TestExtract:
    """`extract()` gives every value a variable holds."""

    @pytest.mark.parametrize(
        ("exclude", "expected"), [(None, [1.0, 2.0, 3.0]), (2.0, [1.0, 3.0])]
    )
    def test_agrees_with_the_raster(self, exclude, expected):
        mesh = make_square_row(VALUES).analysis.extract(exclude_value=exclude)
        raster = make_raster_row(VALUES).analysis.extract(exclude_value=exclude)
        assert mesh.tolist() == raster.tolist() == expected

    def test_several_excluded_values(self):
        mesh = make_square_row(VALUES)
        assert mesh.analysis.extract(exclude_value=[1.0, 3.0]).tolist() == [2.0]

    def test_a_temporal_variable_gives_every_step(self):
        mesh = make_square_row([[1.0, GAP], [3.0, 4.0]])
        assert mesh.analysis.extract().tolist() == [1.0, 3.0, 4.0]

    def test_reading_at_points_needs_both_coordinates(self):
        mesh = make_square_row(VALUES)
        with pytest.raises(ValueError, match="both `x` and `y`"):
            mesh.analysis.extract(0.5)
        with pytest.raises(ValueError, match="both `x` and `y`"):
            mesh.analysis.extract(0.5, 0.5, exclude_value=1.0)


class TestProximity:
    """Targets from a variable, and distances on the ground."""

    def test_ground_distance_agrees_with_the_raster(self):
        cells = [1.0, 0.0, 0.0, 0.0]
        mesh = make_square_row(cells, size=10.0).analysis.proximity(
            distance_units="GEO"
        )
        raster = make_raster_row(cells, size=10.0).analysis.proximity()
        assert mesh.tolist() == [0.0, 10.0, 20.0, 30.0]
        np.testing.assert_allclose(mesh, raster.io.read_array().ravel())

    def test_target_values(self):
        mesh = make_square_row([5.0, 7.0, 0.0, GAP])
        assert mesh.analysis.proximity(target_values=[7.0]).tolist() == [1, 0, 1, 2]
        assert mesh.analysis.proximity().tolist() == [0, 0, 1, 2]

    def test_max_distance(self):
        mesh = make_square_row([1.0, 0.0, 0.0, 0.0])
        assert mesh.analysis.proximity([0], max_distance=1).tolist() == [0, 1, -1, -1]
        np.testing.assert_array_equal(
            mesh.analysis.proximity([0], distance_units="GEO", max_distance=1.5),
            [0.0, 1.0, np.nan, np.nan],
        )

    def test_no_target_at_all(self):
        mesh = make_square_row([0.0, 0.0])
        assert mesh.analysis.proximity().tolist() == [-1, -1]
        assert np.isnan(mesh.analysis.proximity(distance_units="GEO")).all()

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"distance_units": "PIXEL"}, "distance_units must be"),
            ({"max_distance": -1}, "max_distance must be"),
            ({"target_faces": [0], "target_values": [1.0]}, "not both"),
            ({"target_faces": [0], "variable_name": "depth"}, "not both"),
        ],
    )
    def test_what_it_refuses(self, kwargs, message):
        mesh = make_square_row(VALUES)
        with pytest.raises(ValueError, match=message):
            mesh.analysis.proximity(**kwargs)

    def test_a_node_variable_is_refused(self):
        mesh = make_square_row([1.0] * 6, location="node", n=2)
        with pytest.raises(ValueError, match="one value per face"):
            mesh.analysis.proximity()


class TestSieveMerge:
    """`method="merge"` is GDAL's sieve on faces."""

    # No patch here has two largest neighbours of one size, where either answer is right.
    GRID = np.array(
        [
            [1, 1, 1, 2, 2, 2],
            [1, 3, 1, 2, 2, 2],
            [1, 1, 1, 2, 4, 4],
            [5, 5, 1, 2, 2, 2],
        ],
        dtype="int32",
    )

    @pytest.mark.parametrize("threshold", [1, 2, 3, 9])
    def test_agrees_with_the_raster(self, threshold):
        mesh = make_square_grid(self.GRID).analysis.sieve(threshold, method="merge")
        raster = make_raster_grid(self.GRID).analysis.sieve(threshold)
        merged = mesh["depth"].data.reshape(self.GRID.shape)
        np.testing.assert_array_equal(merged, raster.io.read_array())
        assert merged.dtype == self.GRID.dtype

    def test_a_small_neighbour_leads_on_to_a_large_one(self):
        mesh = make_square_row([1, 1, 1, 5, 5, 7])
        merged = mesh.analysis.sieve(3, method="merge")["depth"].data
        assert merged.tolist() == [1, 1, 1, 1, 1, 1]

    def test_small_patches_with_nowhere_to_go_stay(self):
        mesh = make_square_row([1, 2, GAP, 3])
        merged = mesh.analysis.sieve(2, method="merge")["depth"].data
        assert merged.tolist() == [1, 2, GAP, 3]

    def test_the_mask_keeps_a_face_out(self):
        mesh = make_square_row([1, 1, 5, 1, 1])
        mask = [True, True, False, True, True]
        merged = mesh.analysis.sieve(2, method="merge", mask=mask)["depth"].data
        assert merged.tolist() == [1, 1, 5, 1, 1]

    def test_the_mask_splits_the_mesh_when_blanking(self):
        mesh = make_square_row([1.0, 1.0, 5.0, 1.0])
        blanked = mesh.analysis.sieve(2, mask=[True, True, False, True])
        np.testing.assert_array_equal(blanked["depth"].data, [1.0, 1.0, 5.0, np.nan])

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [({"method": "drop"}, "method must be"), ({"mask": [True]}, "one value per")],
    )
    def test_what_it_refuses(self, kwargs, message):
        mesh = make_square_row(VALUES)
        with pytest.raises(ValueError, match=message):
            mesh.analysis.sieve(2, **kwargs)

    def test_a_node_variable_is_refused(self):
        mesh = make_square_row([1.0] * 6, location="node", n=2)
        with pytest.raises(ValueError, match="located on the nodes"):
            mesh.analysis.sieve(2)


class TestFootprint:
    """A table with a CRS, like the raster's."""

    def test_agrees_with_the_raster(self):
        values = [1.0, GAP, 0.0, 4.0]
        mesh = make_square_row(values).analysis.footprint(exclude_values=[0.0])
        raster = make_raster_row(values).analysis.footprint(exclude_values=[0.0])
        assert mesh.crs == raster.crs
        assert mesh["depth"].tolist() == raster["Band_1"].tolist() == [2.0, 2.0]
        assert mesh.union_all().equals(raster.union_all())

    def test_nothing_covered(self):
        mesh = make_square_row([0.0, GAP])
        assert mesh.analysis.footprint(exclude_values=[0.0]) is None


class TestHistogram:
    """The range is given as the raster gives it."""

    def test_out_of_range_values(self):
        mesh = make_square_row([1.0, 2.0, 7.0, 12.0])
        counts, edges = mesh.analysis.get_histogram(2, min_value=0, max_value=10)
        assert counts.tolist() == [2, 1]
        assert edges.tolist() == [0.0, 5.0, 10.0]
        counts, _ = mesh.analysis.get_histogram(
            2, min_value=0, max_value=10, include_out_of_range=True
        )
        assert counts.tolist() == [2, 2]

    def test_one_end_only(self):
        _, edges = make_square_row(VALUES).analysis.get_histogram(2, min_value=-1)
        assert edges.tolist() == [-1.0, 1.0, 3.0]

    def test_what_it_refuses(self):
        mesh = make_square_row(VALUES)
        with pytest.raises(ValueError, match="one or the other"):
            mesh.analysis.get_histogram(value_range=(0, 1), min_value=0)
        with pytest.raises(ValueError, match="runs from"):
            mesh.analysis.get_histogram(min_value=5, max_value=1)


class TestNoDataValue:
    """`astype` and `combine` let the caller choose how a gap is marked."""

    def test_astype_re_marks_a_gap_the_new_type_cannot_hold(self):
        mesh, raster = make_square_row(VALUES), make_raster_row(VALUES)
        with pytest.raises(ValueError, match="cannot mark a gap"):
            mesh.analysis.astype("uint8")
        cast = mesh.analysis.astype("uint8", no_data_value=255)["depth"]
        twin = raster.analysis.astype("uint8", no_data_value=255)
        assert cast.data.tolist() == twin.io.read_array().ravel().tolist()
        assert cast.nodata == 255

    def test_combine_keeps_whole_numbers_whole(self):
        mesh = make_square_row([1, 2, GAP]).analysis.astype("int32")
        total = mesh.analysis.combine(mesh, np.add, no_data_value=-1)["depth"]
        assert total.data.dtype == np.int32
        assert (total.data.tolist(), total.nodata) == ([2, 4, -1], -1)

    def test_combine_without_a_marker_hands_over_every_element(self):
        mesh = make_square_row([1.0, GAP])
        total = mesh.analysis.combine(mesh, np.add, no_data_value=None)["depth"]
        assert (total.data.tolist(), total.nodata) == ([2.0, 2 * GAP], None)

    def test_combine_warns_when_the_marker_is_also_a_result(self):
        mesh = make_square_row([1.0, 2.0])
        with pytest.warns(NoDataCollisionWarning, match="also a value"):
            mesh.analysis.combine(mesh, np.add, no_data_value=4.0)


class TestWhereDrop:
    """`drop=True` removes what the condition did not select."""

    def test_the_faces_go_with_their_nodes(self):
        mesh = make_square_row([1.0, 5.0, GAP, 6.0])
        kept = mesh.analysis.where([False, True, True, False], drop=True)
        assert (kept.n_face, kept.n_node) == (2, 6)
        np.testing.assert_array_equal(
            kept.analysis.masked_values("depth"), [5.0, np.nan]
        )
        assert kept.total_bounds.tolist() == [1.0, 0.0, 3.0, 1.0]

    def test_empty_steps_go_too(self):
        values = np.array([[1.0, 9.0, 1.0], [1.0, 1.0, 1.0], [8.0, 1.0, 1.0]])
        mesh = make_square_row(values)
        kept = mesh.analysis.where(values > 5, drop=True)
        np.testing.assert_array_equal(
            kept["depth"].data, [[np.nan, 9.0], [8.0, np.nan]]
        )

    @pytest.mark.parametrize("cut", ["drop", "isel", "crop"])
    def test_time_on_the_last_axis(self, cut):
        """A file may store `(face, time)`; the faces are cut, not the steps."""
        values = np.arange(8.0).reshape(4, 2)
        mesh = make_square_row([1.0] * 4)
        mesh["depth"]._data = values
        mesh["depth"].shape = values.shape
        mesh["depth"].dimensions = ("mesh2d_nFaces", "time")
        kept = {
            "drop": lambda: mesh.analysis.where(values >= 4, drop=True),
            "isel": lambda: mesh.selection.isel(element=[2, 3]),
            "crop": lambda: mesh.spatial.crop(bbox=(2.0, 0.0, 4.0, 1.0)),
        }[cut]()
        assert kept.n_face == 2
        assert kept["depth"].data.tolist() == [[4.0, 5.0], [6.0, 7.0]]

    def test_a_variable_without_data_is_carried_along(self):
        """There is nothing to cut in it, so it does not stop the mesh from being cut."""
        kept = make_two_triangle_ds(load_data=False).selection.isel(element=[1])
        assert kept.n_face == 1
        assert kept["depth"].data is None

    def test_a_condition_per_face_keeps_every_step(self):
        mesh = make_square_row([[1.0, 2.0], [3.0, 4.0]])
        kept = mesh.analysis.where([False, True], drop=True)
        assert kept["depth"].data.tolist() == [[2.0], [4.0]]

    def test_what_it_refuses(self):
        faces = make_square_row(VALUES)
        with pytest.raises(ValueError, match="selects none"):
            faces.analysis.where([False] * 4, drop=True)
        nodes = make_square_row([1.0] * 6, location="node", n=2)
        with pytest.raises(ValueError, match="located on the nodes"):
            nodes.analysis.where([True] * 6, drop=True)


class TestSamplePoints:
    """`points` takes the table the raster `sample` takes."""

    def test_point_features_are_reprojected(self):
        mesh = make_square_row(VALUES, size=1000.0, x0=500000.0)
        points = GeoDataFrame(
            geometry=[Point(500500.0, 500.0), Point(502500.0, 500.0)], crs=32631
        ).to_crs(4326)
        assert mesh.analysis.sample(points=points).tolist() == [1.0, 3.0]
        assert mesh.analysis.sample(points=FeatureCollection(points)).tolist() == [
            1.0,
            3.0,
        ]

    def test_points_that_declare_no_crs_are_in_the_mesh_own(self):
        points = GeoDataFrame(geometry=[Point(1.5, 0.5)])
        assert make_square_row(VALUES).analysis.sample(points=points).tolist() == [2.0]

    def test_a_table_of_coordinates(self):
        table = pd.DataFrame({"x": [0.5, 3.5, 99.0], "y": [0.5, 0.5, 0.5]})
        np.testing.assert_array_equal(
            make_square_row(VALUES).analysis.sample(points=table),
            [1.0, np.nan, np.nan],
        )

    def test_what_it_refuses(self):
        analysis = make_square_row(VALUES).analysis
        with pytest.raises(ValueError, match="either `points`"):
            analysis.sample("depth")
        with pytest.raises(ValueError, match="either `points`"):
            analysis.sample("depth", 0.5)
        with pytest.raises(ValueError, match="either `points`"):
            analysis.sample("depth", 0.5, 0.5, points=pd.DataFrame())
        with pytest.raises(ValueError, match="'x' and a 'y'"):
            analysis.sample(points=pd.DataFrame({"x": [1.0]}))
        line = GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])])
        with pytest.raises(ValueError, match="not points"):
            analysis.sample(points=line)
        with pytest.raises(TypeError, match="must be a FeatureCollection"):
            analysis.sample(points=[(0.5, 0.5)])


class TestToGeodataframe:
    """One row per element, as points or polygons, trimmed on request."""

    def test_centres_agree_with_the_raster(self):
        mesh = make_square_row(VALUES).vector.to_geodataframe(
            "depth", geometry="point", dropna=True
        )
        raster = make_raster_row(VALUES).vector.to_geodataframe(geometry="point")
        assert isinstance(mesh, FeatureCollection)
        assert mesh.geometry.to_wkt().tolist() == raster.geometry.to_wkt().tolist()
        assert mesh["depth"].tolist() == raster["Band_1"].tolist()

    def test_edges_as_points(self):
        mesh = make_square_row([1.0])
        mesh.mesh._edge_node_connectivity = Connectivity(
            data=np.array([[0, 1], [2, 3]]),
            fill_value=-1,
            cf_role="edge_node_connectivity",
            original_start_index=0,
        )
        table = mesh.vector.to_geodataframe(location="edge", geometry="point")
        assert table.geometry.to_wkt().tolist() == ["POINT (0.5 0)", "POINT (0.5 1)"]

    @pytest.mark.parametrize(("touch", "faces"), [(True, [0, 1, 2]), (False, [1])])
    def test_mask(self, touch, faces):
        region = GeoDataFrame(geometry=[box(1.0, 0.0, 2.0, 1.0)], crs=32631)
        table = make_square_row(VALUES).vector.to_geodataframe(mask=region, touch=touch)
        assert table.index.tolist() == faces

    @pytest.mark.parametrize("touch", [True, False])
    def test_a_mask_over_part_of_a_cell(self, touch):
        """The mask covers a tenth of the first cell, and not its centre (#1974)."""
        region = GeoDataFrame(geometry=[box(0.2, 0.2, 0.3, 0.8)], crs=32631)
        options = {"mask": region, "touch": touch, "geometry": "polygon"}
        values = [1.0, 2.0, 3.0]
        mesh = make_square_row(values).vector.to_geodataframe("depth", **options)
        raster = make_raster_row(values)
        table = raster.vector.to_geodataframe(**options)
        outlines = raster.vector.to_geodataframe(**options, values=False)
        assert mesh["depth"].tolist() == ([1.0] if touch else [])
        assert table["Band_1"].tolist() == mesh["depth"].tolist()
        assert len(outlines) == len(mesh)

    def test_a_mask_in_another_crs(self):
        mesh = make_square_row(VALUES, size=1000.0, x0=500000.0)
        region = GeoDataFrame(
            geometry=[box(501200.0, 200.0, 501800.0, 800.0)], crs=32631
        ).to_crs(4326)
        table = mesh.vector.to_geodataframe(mask=region)
        assert table.index.tolist() == [1]

    def test_crs_relabels(self):
        """The coordinates stay, so a CRS that replaces another is announced (#1974)."""
        vector = make_square_row(VALUES).vector
        with pytest.warns(UserWarning, match="relabels the CRS") as caught:
            table = vector.to_geodataframe(crs=3857)
        assert caught[0].filename == __file__
        assert table.crs.to_epsg() == 3857
        assert table.total_bounds.tolist() == [0.0, 0.0, 4.0, 1.0]

    def test_the_same_crs_is_not_announced(self, recwarn):
        make_square_row(VALUES).vector.to_geodataframe(crs="EPSG:32631")
        assert not [w for w in recwarn.list if "relabels" in str(w.message)]

    def test_what_it_refuses(self):
        vector = make_square_row(VALUES).vector
        with pytest.raises(ValueError, match="geometry must be"):
            vector.to_geodataframe(geometry="line")
        with pytest.raises(ValueError, match="only the faces"):
            vector.to_geodataframe(location="node", geometry="polygon")
        with pytest.raises(ValueError, match="dropna=True needs"):
            vector.to_geodataframe(dropna=True)
        with pytest.raises(ValueError, match="dropna=True needs"):
            vector.to_geodataframe("depth", location="node", dropna=True)


class TestRenamedArguments:
    """The names follow the raster's, and the old ones still work."""

    def test_isin(self):
        mesh = make_square_row(VALUES)
        flags = mesh.analysis.isin(test_elements=[2.0])["depth"].data
        with pytest.warns(DeprecationWarning, match="test_elements"):
            old = mesh.analysis.isin(test_values=[2.0])["depth"].data
        assert flags.tolist() == old.tolist() == [False, True, False, False]

    def test_cluster(self):
        mesh = make_square_row(VALUES)
        labels = mesh.vector.cluster(lower_bound=1, upper_bound=2)["depth"].data
        with pytest.warns(DeprecationWarning, match="_bound"):
            old = mesh.vector.cluster(lower=1, upper=2)["depth"].data
        assert labels.tolist() == old.tolist() == [1, 1, 0, 0]


@pytest.mark.plot
class TestContour:
    """Lines and bands through the values, never through a gap."""

    RAMP = np.tile(np.arange(6.0), (4, 1))

    def test_interval_picks_the_levels_the_raster_picks(self):
        mesh = make_square_grid(self.RAMP).vector.contour(interval=2.0, base=1.0)
        raster = make_raster_grid(self.RAMP).vector.contour(interval=2.0, base=1.0)
        assert isinstance(mesh, FeatureCollection)
        # The level at the very maximum runs along the mesh edge; a raster stops half a cell
        # short of its own.
        assert {level for level in mesh["level"] if level < 5} == {1.0, 3.0}
        assert {level for level in raster["elev"] if level < 5} == {1.0, 3.0}

    def test_attribute(self):
        table = make_square_grid(self.RAMP).vector.contour([2.0], attribute="elev")
        assert table["elev"].unique().tolist() == [2.0]

    def test_polygonize_covers_the_values_once(self):
        mesh = make_square_grid(self.RAMP)
        bands = mesh.vector.contour(interval=2.0, polygonize=True)
        assert sorted(set(zip(bands["level_min"], bands["level_max"]))) == [
            (0.0, 2.0),
            (2.0, 4.0),
            (4.0, 6.0),
        ]
        assert bands.crs == mesh.crs
        assert bands.area.sum() == pytest.approx(mesh.analysis.domain_area())
        assert bands.union_all().area == pytest.approx(mesh.analysis.domain_area())

    def test_polygonize_keeps_a_hole(self):
        peak = np.zeros((7, 7))
        peak[2:5, 2:5] = 10.0
        bands = make_square_grid(peak).vector.contour(
            [-1.0, 5.0, 11.0], polygonize=True
        )
        ring = bands[bands["level_min"] == -1.0]
        assert len(ring) == 1
        assert len(ring.geometry.iloc[0].interiors) == 1

    def test_polygonize_with_gaps_that_touch_at_a_corner(self):
        """Holes that share a corner once cost the whole band around them."""
        rng = np.random.default_rng(0)
        holed = rng.uniform(0.0, 10.0, size=(12, 12))
        holed[rng.random(holed.shape) < 0.3] = GAP
        mesh = make_square_grid(holed)
        bands = mesh.vector.contour(interval=2.0, polygonize=True)
        assert bands.is_valid.all()
        assert bands.area.sum() == pytest.approx(mesh.analysis.domain_area("depth"))

    def test_an_island_inside_a_hole(self):
        rings = np.zeros((11, 11))
        rings[2:9, 2:9] = 10.0
        rings[4:7, 4:7] = 0.0
        mesh = make_square_grid(rings)
        bands = mesh.vector.contour([-1.0, 5.0, 11.0], polygonize=True)
        assert bands["level_min"].tolist().count(-1.0) == 2
        assert bands.area.sum() == pytest.approx(mesh.analysis.domain_area())

    def test_a_gap_is_not_contoured(self):
        """Read as a number, the gap ringed itself with every level down to -9999."""
        holed = self.RAMP.copy()
        holed[1:3, 4] = GAP
        lines = make_square_grid(holed).vector.contour([1.0, 3.0])
        hole = box(4.0, 1.0, 5.0, 3.0)
        assert set(lines["level"]) == {1.0, 3.0}
        assert not lines.intersects(hole.buffer(-1e-6)).any()

    def test_a_gap_on_the_nodes(self):
        mesh = make_square_row([0.0, 1.0, GAP, 0.0, 1.0, GAP], location="node", n=2)
        lines = mesh.vector.contour([0.5, 1.5])
        assert lines["level"].tolist() == [0.5]

    def test_what_it_refuses(self):
        vector = make_square_grid(self.RAMP).vector
        with pytest.raises(ValueError, match="not both"):
            vector.contour([1.0], interval=1.0)
        with pytest.raises(ValueError, match="must be positive"):
            vector.contour(interval=0.0)
        empty = make_square_row([GAP, GAP]).vector
        with pytest.raises(ValueError, match="no data to contour"):
            empty.contour([1.0])

    def test_the_old_name(self):
        vector = make_square_grid(self.RAMP).vector
        with pytest.warns(DeprecationWarning, match="fixed_levels"):
            lines = vector.contour(levels=[2.0])
        assert set(lines["level"]) == {2.0}
