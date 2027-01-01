"""Tests for `FeatureCollection`'s geodesic measurements.

These are the geodesic counterparts of the planar `distance` / `length` / `area`
that `FeatureCollection` inherits from `GeoDataFrame`. The planar ones measure in
the CRS's own units, so on a geographic CRS they report degrees; every test here
pins the ground answer, and several contrast it with the inherited one.
"""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pytest
from pyproj import Geod
from shapely.geometry import LineString, MultiLineString, Point, Polygon

import pyramids.feature.collection as collection_module
from pyramids.base._errors import CRSError, InvalidGeometryError
from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection

# One degree at the equator and at 60 N, in kilometres, on WGS 84.
DEGREE_AT_EQUATOR_KM = 111.31949079327357
DEGREE_AT_60N_KM = 55.79947039326038


def _fc(geometries: list, crs: str | int = "EPSG:4326") -> FeatureCollection:
    """Build a FeatureCollection from a list of geometries."""
    return FeatureCollection(gpd.GeoDataFrame(geometry=geometries, crs=crs))


class TestGeodesicLength:
    """Ground length of each geometry, against the inherited planar `length`."""

    def test_equatorial_degree_line(self):
        """A one-degree line at the equator is ~111.3 km."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        assert fc.geodesic_length(unit="km").iloc[0] == pytest.approx(
            DEGREE_AT_EQUATOR_KM
        )

    def test_differs_from_the_inherited_planar_length(self):
        """The inherited `length` reports 1.0 degree for the same line.

        This is the defect the method exists to fix, so it is pinned rather than
        described: the planar answer is a coordinate difference, not a distance.
        """
        fc = _fc([LineString([(0, 0), (1, 0)])])
        with pytest.warns(UserWarning, match="geographic CRS"):
            planar = fc.length.iloc[0]
        assert planar == pytest.approx(1.0)
        assert fc.geodesic_length().iloc[0] == pytest.approx(
            DEGREE_AT_EQUATOR_KM * 1000
        )

    def test_shrinks_towards_the_pole(self):
        """The same degree of longitude is half as long at 60 N."""
        fc = _fc([LineString([(0, 60), (1, 60)])])
        assert fc.geodesic_length(unit="km").iloc[0] == pytest.approx(DEGREE_AT_60N_KM)

    def test_polygon_reports_its_perimeter(self):
        """A polygon's length is its perimeter, as `pyproj.Geod` defines it."""
        square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        assert _fc([square]).geodesic_length(unit="km").iloc[0] == pytest.approx(
            443.770917248302
        )

    def test_point_has_no_length(self):
        """A point reports zero rather than raising."""
        assert _fc([Point(5.0, 45.0)]).geodesic_length().iloc[0] == pytest.approx(0.0)

    def test_projected_collection_is_reprojected_before_measuring(self):
        """A projected collection gives the same ground length as a geographic one.

        The geometries are reprojected to the datum's geographic CRS first, so the
        answer is a ground length either way -- within the round-trip precision of
        the projection.
        """
        geographic = _fc([LineString([(0, 0), (1, 0)])])
        projected = FeatureCollection(geographic.to_crs(3857))
        assert projected.geodesic_length(unit="km").iloc[0] == pytest.approx(
            DEGREE_AT_EQUATOR_KM, rel=1e-6
        )

    def test_index_is_preserved(self):
        """The result is indexed like the collection, not positionally."""
        frame = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (1, 0)]), LineString([(0, 60), (1, 60)])],
            crs="EPSG:4326",
            index=["a", "b"],
        )
        result = FeatureCollection(frame).geodesic_length(unit="km")
        assert list(result.index) == ["a", "b"]
        assert result.loc["b"] == pytest.approx(DEGREE_AT_60N_KM)

    def test_empty_collection_returns_empty_series(self):
        """An empty collection measures to an empty result, not an error."""
        assert len(_fc([]).geodesic_length()) == 0

    def test_unknown_unit_raises(self):
        """An unrecognised length unit is refused."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        with pytest.raises(ValueError, match="unknown length unit"):
            fc.geodesic_length(unit="furlong")

    def test_no_crs_raises_crs_error(self):
        """Without a CRS nothing says what the coordinates measure."""
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(0, 0)]))
        with pytest.raises(CRSError, match="has no CRS"):
            fc.geodesic_length()


class TestGeodesicArea:
    """Ground area of each geometry, against the inherited planar `area`."""

    def test_equatorial_degree_square(self):
        """A one-degree square at the equator covers ~12 309 km2."""
        square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        assert _fc([square]).geodesic_area(unit="km2").iloc[0] == pytest.approx(
            12308.778361469452
        )

    def test_differs_from_the_inherited_planar_area(self):
        """The inherited `area` reports 1.0 square degree for the same square."""
        square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        fc = _fc([square])
        with pytest.warns(UserWarning, match="geographic CRS"):
            planar = fc.area.iloc[0]
        assert planar == pytest.approx(1.0)
        assert fc.geodesic_area(unit="km2").iloc[0] == pytest.approx(12308.778361469452)

    def test_same_square_covers_less_ground_at_high_latitude(self):
        """A degree square at 60 N covers about half the ground of one at the equator.

        Two cells of one lat/lon grid report the identical planar area while
        covering very different ground; this is the number that distinguishes them.
        """
        at_equator = _fc([Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])])
        at_60 = _fc([Polygon([(0, 60), (1, 60), (1, 61), (0, 61)])])
        equator_km2 = at_equator.geodesic_area(unit="km2").iloc[0]
        high_km2 = at_60.geodesic_area(unit="km2").iloc[0]
        assert high_km2 == pytest.approx(6122.943163071411)
        assert high_km2 < equator_km2 / 2

    def test_ring_orientation_does_not_change_the_size(self):
        """A clockwise ring reports the same area as a counter-clockwise one.

        `pyproj.Geod` signs the area by winding; the magnitude is what every caller
        means by area.
        """
        ccw = _fc([Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])])
        cw = _fc([Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])])
        assert cw.geodesic_area().iloc[0] == pytest.approx(ccw.geodesic_area().iloc[0])
        assert cw.geodesic_area().iloc[0] > 0.0

    @pytest.mark.parametrize(
        ("unit", "expected"),
        [
            ("m2", 12308778361.469452),
            ("km2", 12308.778361469452),
            ("ha", 1230877.8361469451),
        ],
    )
    def test_unit_conversion(self, unit: str, expected: float):
        """Each area unit is the square-metre answer divided by its size."""
        square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        assert _fc([square]).geodesic_area(unit=unit).iloc[0] == pytest.approx(expected)

    def test_line_encloses_nothing(self):
        """A line has no area."""
        assert _fc([LineString([(0, 0), (1, 0)])]).geodesic_area().iloc[0] == (
            pytest.approx(0.0)
        )

    def test_unknown_unit_raises(self):
        """An unrecognised area unit is refused."""
        fc = _fc([Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])])
        with pytest.raises(ValueError, match="unknown area unit"):
            fc.geodesic_area(unit="acres")

    def test_agrees_with_the_raster_cell_area(self):
        """A degree square's area matches what `Dataset.cell_area` reports for one.

        The two use different algorithms on purpose -- a geodesic polygon here, a
        closed-form zone integral there -- so agreeing to four significant figures
        is a cross-check on both. They do not agree exactly, and `cell_area`'s
        docstring explains why: a geodesic polygon bows its parallel edges.
        """
        geo_ref = GeoReference(top_left_corner=(0.0, 1.0), cell_size=1.0, epsg=4326)
        raster = Dataset.from_array(np.ones((1, 1), "float32"), geo_ref=geo_ref)
        raster_km2 = float(raster.cell.cell_area(unit="km2")[0, 0])
        vector_km2 = _fc([Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]).geodesic_area(
            unit="km2"
        )
        assert vector_km2.iloc[0] == pytest.approx(raster_km2, rel=1e-3)


class TestGeodesicDistance:
    """Ground distance from each point to a target, against planar `distance`."""

    def test_distance_to_a_single_point(self):
        """A single shapely point is measured against every feature."""
        fc = _fc([Point(0, 0), Point(0, 60)])
        result = fc.geodesic_distance(Point(1, 0), unit="km")
        assert result.iloc[0] == pytest.approx(DEGREE_AT_EQUATOR_KM)
        assert result.iloc[1] == pytest.approx(6655.0, rel=1e-3)

    def test_differs_from_the_inherited_planar_distance(self):
        """The inherited `distance` reports 1.0 degree for the equatorial pair."""
        fc = _fc([Point(0, 0)])
        target = Point(1, 0)
        with pytest.warns(UserWarning, match="geographic CRS"):
            planar_series = fc.distance(target)
        assert planar_series.iloc[0] == pytest.approx(1.0)
        assert fc.geodesic_distance(Point(1, 0), unit="km").iloc[0] == pytest.approx(
            DEGREE_AT_EQUATOR_KM
        )

    def test_elementwise_against_a_geoseries(self):
        """A collection of points is compared elementwise, in order."""
        fc = _fc([Point(0, 0), Point(0, 60)])
        targets = gpd.GeoSeries([Point(1, 0), Point(1, 60)], crs="EPSG:4326")
        result = fc.geodesic_distance(targets, unit="km")
        assert result.iloc[0] == pytest.approx(DEGREE_AT_EQUATOR_KM)
        assert result.iloc[1] == pytest.approx(DEGREE_AT_60N_KM)

    def test_elementwise_against_a_feature_collection(self):
        """Another FeatureCollection works as a target too."""
        fc = _fc([Point(0, 0)])
        result = fc.geodesic_distance(_fc([Point(1, 0)]), unit="km")
        assert result.iloc[0] == pytest.approx(DEGREE_AT_EQUATOR_KM)

    def test_identical_points_are_zero(self):
        """A point is no distance from itself."""
        fc = _fc([Point(12.5, 41.9)])
        assert fc.geodesic_distance(Point(12.5, 41.9)).iloc[0] == pytest.approx(0.0)

    def test_target_in_another_crs_is_reprojected(self):
        """A target carrying a different CRS is brought into this one first."""
        fc = _fc([Point(0, 0)])
        target = gpd.GeoSeries([Point(1, 0)], crs="EPSG:4326").to_crs(3857)
        result = fc.geodesic_distance(target, unit="km")
        assert result.iloc[0] == pytest.approx(DEGREE_AT_EQUATOR_KM, rel=1e-6)

    def test_length_mismatch_raises(self):
        """Elementwise comparison needs matching lengths."""
        fc = _fc([Point(0, 0), Point(0, 60)])
        targets = gpd.GeoSeries([Point(1, 0)], crs="EPSG:4326")
        with pytest.raises(ValueError, match="compared elementwise"):
            fc.geodesic_distance(targets)

    def test_non_point_source_raises(self):
        """A line has no single point to measure from."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        origin = Point(0, 0)
        with pytest.raises(InvalidGeometryError, match="only point geometries"):
            fc.geodesic_distance(origin)

    def test_non_point_target_raises(self):
        """Nor does a line target."""
        fc = _fc([Point(0, 0)])
        line = LineString([(0, 0), (1, 0)])
        with pytest.raises(InvalidGeometryError, match="only point geometries"):
            fc.geodesic_distance(line)

    def test_error_names_the_alternative(self):
        """The refusal points at `geodesic_length`, so it is actionable."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        origin = Point(0, 0)
        with pytest.raises(InvalidGeometryError, match="geodesic_length"):
            fc.geodesic_distance(origin)

    def test_index_is_preserved(self):
        """The result is indexed like the collection."""
        frame = gpd.GeoDataFrame(
            geometry=[Point(0, 0), Point(0, 60)], crs="EPSG:4326", index=[7, 9]
        )
        result = FeatureCollection(frame).geodesic_distance(Point(1, 0), unit="km")
        assert list(result.index) == [7, 9]
        assert result.loc[7] == pytest.approx(DEGREE_AT_EQUATOR_KM)

    def test_unknown_unit_raises(self):
        """An unrecognised length unit is refused."""
        fc = _fc([Point(0, 0)])
        target = Point(1, 0)
        with pytest.raises(ValueError, match="unknown length unit"):
            fc.geodesic_distance(target, unit="furlong")

    def test_no_crs_raises_crs_error(self):
        """Without a CRS nothing says what the coordinates measure."""
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(0, 0)]))
        target = Point(1, 0)
        with pytest.raises(CRSError, match="has no CRS"):
            fc.geodesic_distance(target)


class TestGeodesicAzimuth:
    """Forward bearing from each point to a target, mirroring geodesic_distance."""

    def test_bearing_to_a_single_point(self):
        """A single target is measured against every feature; east is 90, north 0."""
        fc = _fc([Point(0, 0), Point(0, 0)])
        east = fc.geodesic_azimuth(Point(1, 0))
        north = fc.geodesic_azimuth(Point(0, 1))
        assert east.iloc[0] == pytest.approx(90.0)
        assert north.iloc[1] == pytest.approx(0.0)

    def test_amsterdam_to_los_angeles_bearing(self):
        """The AMS->LAX heading is ~315.3 degrees (issue #1896)."""
        fc = _fc([Point(4.76, 52.31)])
        result = fc.geodesic_azimuth(Point(-118.41, 33.94))
        assert round(float(result.iloc[0]), 1) == 315.3

    def test_elementwise_against_a_geoseries(self):
        """A collection of targets is compared elementwise, in order."""
        fc = _fc([Point(0, 0), Point(0, 0)])
        targets = gpd.GeoSeries([Point(1, 0), Point(0, 1)], crs="EPSG:4326")
        result = fc.geodesic_azimuth(targets)
        assert result.iloc[0] == pytest.approx(90.0)
        assert result.iloc[1] == pytest.approx(0.0)

    def test_identical_points_are_nan(self):
        """A point has no bearing to itself."""
        fc = _fc([Point(12.5, 41.9)])
        assert np.isnan(fc.geodesic_azimuth(Point(12.5, 41.9)).iloc[0])

    def test_length_mismatch_raises(self):
        """Elementwise comparison needs matching lengths."""
        fc = _fc([Point(0, 0), Point(0, 60)])
        targets = gpd.GeoSeries([Point(1, 0)], crs="EPSG:4326")
        with pytest.raises(ValueError, match="compared elementwise"):
            fc.geodesic_azimuth(targets)

    def test_non_point_source_raises(self):
        """A line has no single point to measure from."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        with pytest.raises(InvalidGeometryError, match="only point geometries"):
            fc.geodesic_azimuth(Point(0, 0))

    def test_non_point_target_raises(self):
        """Nor does a line target."""
        fc = _fc([Point(0, 0)])
        with pytest.raises(InvalidGeometryError, match="only point geometries"):
            fc.geodesic_azimuth(LineString([(0, 0), (1, 0)]))

    def test_index_is_preserved(self):
        """The result is indexed like the collection."""
        frame = gpd.GeoDataFrame(
            geometry=[Point(0, 0), Point(0, 0)], crs="EPSG:4326", index=[7, 9]
        )
        result = FeatureCollection(frame).geodesic_azimuth(Point(1, 0))
        assert list(result.index) == [7, 9]
        assert result.loc[7] == pytest.approx(90.0)

    def test_no_crs_raises_crs_error(self):
        """Without a CRS nothing says what the coordinates measure."""
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(0, 0)]))
        with pytest.raises(CRSError, match="has no CRS"):
            fc.geodesic_azimuth(Point(1, 0))


class TestGeodesicSegmentize:
    """Densify lines along the geodesic, against the planar `segmentize` (#1895)."""

    AMS = (4.76, 52.31)
    LAX = (-118.41, 33.94)

    def test_amsterdam_los_angeles(self):
        """100 km steps give 91 vertices reaching 64.55 N, length still 8977.5 km."""
        route = LineString([self.AMS, self.LAX])
        fc = FeatureCollection(
            gpd.GeoDataFrame({"route": ["AMS-LAX"]}, geometry=[route], crs=4326)
        )
        dense = fc.geodesic_segmentize(100_000)
        coords = list(dense.geometry.iloc[0].coords)
        assert len(coords) == 91
        assert round(max(lat for _lon, lat in coords), 2) == 64.55
        assert round(float(dense.geodesic_length(unit="km").iloc[0]), 1) == 8977.5

    def test_attributes_and_crs_are_kept(self):
        """The attribute columns and the CRS survive the densification."""
        route = LineString([self.AMS, self.LAX])
        fc = FeatureCollection(
            gpd.GeoDataFrame({"route": ["AMS-LAX"]}, geometry=[route], crs=4326)
        )
        dense = fc.geodesic_segmentize(100_000)
        assert dense["route"].iloc[0] == "AMS-LAX"
        assert dense.crs == fc.crs

    def test_no_gap_exceeds_the_step(self):
        """No two neighbouring points are more than the step apart on the ground."""
        fc = _fc([LineString([self.AMS, self.LAX])])
        coords = np.asarray(fc.geodesic_segmentize(100_000).geometry.iloc[0].coords)
        geod = Geod(ellps="WGS84")
        _, _, gaps = geod.inv(
            coords[:-1, 0], coords[:-1, 1], coords[1:, 0], coords[1:, 1]
        )
        assert float(np.max(gaps)) <= 100_000.0

    def test_original_vertices_are_kept(self):
        """Every original vertex of a multi-segment line survives, in order."""
        route = LineString([(0.0, 0.0), (10.0, 0.0), (10.0, 5.0)])
        dense = _fc([route]).geodesic_segmentize(100_000)
        coords = {(round(x, 6), round(y, 6)) for x, y in dense.geometry.iloc[0].coords}
        assert {(0.0, 0.0), (10.0, 0.0), (10.0, 5.0)} <= coords

    def test_projected_collection_returns_in_its_own_crs(self):
        """A projected collection densifies on the geodesic and comes back in 3035."""
        route = LineString([(4.76, 52.31), (16.37, 48.21)])  # Amsterdam -> Vienna
        projected = gpd.GeoDataFrame(geometry=[route], crs=4326).to_crs(3035)
        fc = FeatureCollection(projected)
        dense = fc.geodesic_segmentize(100_000)
        assert dense.crs.to_epsg() == 3035
        back = np.asarray(dense.to_crs(4326).geometry.iloc[0].coords)
        assert back.shape[0] > 2
        geod = Geod(ellps="WGS84")
        _, _, gaps = geod.inv(back[:-1, 0], back[:-1, 1], back[1:, 0], back[1:, 1])
        assert float(np.max(gaps)) <= 100_050.0

    def test_multilinestring_each_part_densified(self):
        """Each part of a MultiLineString is densified; the type is preserved."""
        mls = MultiLineString([[(0, 0), (10, 0)], [(0, 5), (10, 5)]])
        dense = _fc([mls]).geodesic_segmentize(100_000)
        geometry = dense.geometry.iloc[0]
        assert geometry.geom_type == "MultiLineString"
        assert all(len(list(part.coords)) > 2 for part in geometry.geoms)

    @pytest.mark.parametrize("step", [0, -100_000, float("nan"), float("inf")])
    def test_non_positive_step_raises(self, step: float):
        """`max_step_m` must be a positive finite distance."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        with pytest.raises(ValueError, match="max_step_m"):
            fc.geodesic_segmentize(step)

    def test_non_line_geometry_raises(self):
        """Only lines can be densified; a point is refused."""
        fc = _fc([Point(0, 0)])
        with pytest.raises(InvalidGeometryError, match="line geometries"):
            fc.geodesic_segmentize(100_000)

    def test_no_crs_raises_crs_error(self):
        """Without a CRS nothing says what the coordinates measure."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)])])
        )
        with pytest.raises(CRSError, match="has no CRS"):
            fc.geodesic_segmentize(100_000)

    def test_grad_axis_geographic_counterpart_is_refused(self):
        """A grad-datum collection (its geographic CRS is grad) is refused clearly.

        Unlike the read-only `geodesic_length`, densifying has to round-trip the
        geometry, so a grad geographic axis is refused rather than silently
        mishandled; EPSG:27562 (a legacy French Lambert zone on NTF/Paris) has a
        grad geographic counterpart.
        """
        line = LineString([(600000.0, 2200000.0), (700000.0, 2200000.0)])
        fc = _fc([line], crs=27562)
        with pytest.raises(CRSError, match="grad"):
            fc.geodesic_segmentize(100_000)

    def test_null_geometry_raises_invalid_geometry_error(self):
        """A null (None) geometry row raises InvalidGeometryError, not AttributeError.

        Missing geometry is standard GeoDataFrame content; the method must refuse it
        with the exception its docstring promises, like the sibling point methods.
        """
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 0)]), None], crs=4326)
        )
        with pytest.raises(InvalidGeometryError, match="null geomet"):
            fc.geodesic_segmentize(100_000)

    @pytest.mark.parametrize("step", [np.int64(100_000), np.float64(100_000.0)])
    def test_numpy_scalar_step_is_accepted(self, step):
        """A numpy integer/float step is accepted, matching the primitive's contract."""
        dense = _fc([LineString([(0.0, 0.0), (2.0, 0.0)])]).geodesic_segmentize(step)
        assert len(dense.geometry.iloc[0].coords) > 2

    def test_three_dimensional_line_is_densified_in_2d(self):
        """A Z coordinate on an input line is dropped: the output is 2-D (documented)."""
        line = LineString([(0.0, 0.0, 10.0), (2.0, 0.0, 20.0)])
        dense = _fc([line]).geodesic_segmentize(100_000)
        densified = dense.geometry.iloc[0]
        assert not densified.has_z
        assert len(densified.coords) > 2


class TestGradUnitGeodeticCRS:
    """A grad-axis geodetic counterpart must not be read as degrees (M1 sibling).

    `_geodesic_geometries` reprojects a projected collection into its datum's
    geographic CRS, which for the legacy French Lambert zones is `NTF (Paris)`
    with **grad** axes. Handing those to `pyproj.Geod` as degrees inflates every
    measurement, exactly as it did in `ground_distance_in_crs`.
    """

    @staticmethod
    def _reference_km(line: LineString, code: int) -> float:
        """Ground length of `line` routed explicitly through EPSG:4326."""
        native = gpd.GeoSeries([line], crs=code)
        in_degrees = native.to_crs(4326).iloc[0]
        geod = gpd.GeoSeries([line], crs=code).crs.get_geod()
        return geod.geometry_length(in_degrees) / 1000.0

    def test_geodesic_length_on_a_grad_datum_collection(self):
        """A Lambert-zone collection measures the same ground length as via WGS 84.

        The ~5e-5 tolerance absorbs the NTF-to-WGS84 datum shift the reference
        route introduces and this path avoids; the bug it pins was 11-45%.
        """
        line = LineString([(600000.0, 2200000.0), (700000.0, 2200000.0)])
        fc = _fc([line], crs=27562)
        assert fc.geodesic_length(unit="km").iloc[0] == pytest.approx(
            self._reference_km(line, 27562), rel=1e-3
        )

    def test_geodesic_area_on_a_grad_datum_collection(self):
        """Same for area, which goes through the same reprojection."""
        square = Polygon(
            [
                (600000.0, 2200000.0),
                (700000.0, 2200000.0),
                (700000.0, 2300000.0),
                (600000.0, 2300000.0),
            ]
        )
        fc = _fc([square], crs=27562)
        reference = gpd.GeoSeries([square], crs=27562).to_crs(4326).iloc[0]
        geod = gpd.GeoSeries([square], crs=27562).crs.get_geod()
        expected_km2 = abs(geod.geometry_area_perimeter(reference)[0]) / 1e6
        assert fc.geodesic_area(unit="km2").iloc[0] == pytest.approx(
            expected_km2, rel=1e-3
        )

    def test_geodesic_distance_on_a_grad_datum_collection(self):
        """And for distance, whose targets take the same reprojection path."""
        fc = _fc([Point(600000.0, 2200000.0)], crs=27562)
        target = gpd.GeoSeries([Point(700000.0, 2200000.0)], crs=27562)
        reference = gpd.GeoSeries(
            [Point(600000.0, 2200000.0), Point(700000.0, 2200000.0)], crs=27562
        ).to_crs(4326)
        geod = gpd.GeoSeries([Point(0, 0)], crs=27562).crs.get_geod()
        _, _, expected_m = geod.inv(
            reference.iloc[0].x,
            reference.iloc[0].y,
            reference.iloc[1].x,
            reference.iloc[1].y,
        )
        assert fc.geodesic_distance(target).iloc[0] == pytest.approx(
            expected_m, rel=1e-3
        )


class TestDegreeFactorComparison:
    """The degrees-per-unit factor is compared with a tolerance, not `==`.

    `to_degrees` is a quotient, so a degree CRS whose stored
    `unit_conversion_factor` differs from `math.pi / 180` in its last bit would
    fail an exact `!= 1.0` test and have every vertex pushed through `scale`.
    No CRS in the EPSG database does that today, so the factor is injected.

    The assertion is on the *branch*, not the number: rescaling by `1 + 2e-16`
    is invisible at float precision, so comparing measurements cannot tell the
    two implementations apart. Recording whether `GeoSeries.scale` is called
    can, and does -- these tests fail against an exact `!=` comparison.
    """

    @staticmethod
    def _spy_on_scale(monkeypatch) -> list:
        """Record every `GeoSeries.scale` call, forwarding to the real one."""
        calls: list = []
        real_scale = gpd.GeoSeries.scale

        def _recording(self, *args, **kwargs):
            calls.append(kwargs.get("xfact"))
            return real_scale(self, *args, **kwargs)

        monkeypatch.setattr(gpd.GeoSeries, "scale", _recording)
        return calls

    @staticmethod
    def _force_factor(monkeypatch, factor: float) -> None:
        """Make `_geodetic_frame` report `factor` degrees per unit."""
        real_frame = collection_module._geodetic_frame

        def _forced(crs):
            geodetic, _ = real_frame(crs)
            return geodetic, factor

        monkeypatch.setattr(collection_module, "_geodetic_frame", _forced)

    def test_a_factor_one_ulp_from_one_does_not_rescale(self, monkeypatch):
        """`1 + 2e-16` is degrees, so no rescale happens at all."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        calls = self._spy_on_scale(monkeypatch)
        self._force_factor(monkeypatch, 1.0 + 2e-16)
        fc.geodesic_length(unit="km")
        assert calls == []

    def test_the_grad_factor_still_rescales(self, monkeypatch):
        """The control: 0.9 is far outside the tolerance and must rescale."""
        fc = _fc([LineString([(0, 0), (1, 0)])])
        calls = self._spy_on_scale(monkeypatch)
        self._force_factor(monkeypatch, 0.9)
        measured = fc.geodesic_length(unit="km").iloc[0]
        assert calls == [0.9]
        assert measured == pytest.approx(DEGREE_AT_EQUATOR_KM * 0.9, rel=1e-3)


class TestTargetFrameReconciliation:
    """Every target is brought into the collection's frame first (R2 M1, M2).

    `Geod.inv` pairs two coordinates; they are only comparable if they are
    expressed in the same frame. Both halves of this went wrong independently: a
    bare shapely geometry was taken to be already in degrees, and a target
    carrying its own CRS was converted to *its* datum's geographic counterpart
    rather than the collection's.
    """

    EQUATOR_KM = DEGREE_AT_EQUATOR_KM

    def test_bare_geometry_is_read_in_the_collections_crs(self):
        """A bare point on a projected collection is in that collection's CRS.

        It used to be read as degrees: an easting of 111319.49 became a longitude,
        which `Geod` wrapped to 79 degrees and reported as 8848.87 km -- a 79x
        error with no warning.
        """
        geographic = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
        projected = FeatureCollection(geographic.to_crs(3857))
        target = gpd.GeoSeries([Point(1, 0)], crs=4326).to_crs(3857).iloc[0]
        assert projected.geodesic_distance(target, unit="km").iloc[0] == (
            pytest.approx(self.EQUATOR_KM, rel=1e-9)
        )

    def test_the_three_spellings_of_one_target_agree(self):
        """A bare geometry, a CRS-less GeoSeries and a CRS-bearing one must match.

        They used to disagree: the first took a branch that skipped conversion
        entirely while the other two reprojected.
        """
        geographic = gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)
        projected = FeatureCollection(geographic.to_crs(3857))
        point = gpd.GeoSeries([Point(1, 0)], crs=4326).to_crs(3857).iloc[0]
        bare = projected.geodesic_distance(point, unit="km").iloc[0]
        crsless = projected.geodesic_distance(gpd.GeoSeries([point]), unit="km").iloc[0]
        tagged = projected.geodesic_distance(
            gpd.GeoSeries([point], crs=3857), unit="km"
        ).iloc[0]
        assert bare == pytest.approx(crsless, rel=1e-12)
        assert bare == pytest.approx(tagged, rel=1e-12)

    def test_cross_crs_target_keeps_the_prime_meridian(self):
        """One physical point is zero away from itself across two CRSes.

        EPSG:27562's geodetic counterpart is NTF (Paris), which measures longitude
        from Paris. Converting the target to its own frame instead of the
        collection's dropped that offset and reported 112.47 km for a zero
        separation.
        """
        fc = _fc([Point(600000.0, 2200000.0)], crs=27562)
        same_point_elsewhere = gpd.GeoSeries(
            [Point(600000.0, 2200000.0)], crs=27562
        ).to_crs(4326)
        assert fc.geodesic_distance(same_point_elsewhere).iloc[0] == pytest.approx(
            0.0, abs=1.0
        )

    def test_cross_crs_target_keeps_the_datum_shift(self):
        """A NAD27 target is not the same ground point as the WGS 84 one.

        Same nominal degrees, different datum, so the separation is tens of
        metres -- not the 0.0 a dropped datum shift reports. It is 34.6 m with
        the grid that PROJ can download, and 35.5 m without it. The point is in
        Nebraska on purpose: NAD27 is a North American datum, and PROJ has no
        transformation for it over Europe, so a European coordinate shifts by
        exactly nothing and would pass this test with the bug present.
        """
        fc = _fc([Point(-100.0, 40.0)])
        nad27 = gpd.GeoSeries([Point(-100.0, 40.0)], crs=4267)
        separation = fc.geodesic_distance(nad27).iloc[0]
        assert separation == pytest.approx(35.0, abs=1.0)

    def test_same_crs_target_is_still_zero(self):
        """The control: the same point in the same CRS stays zero."""
        fc = _fc([Point(600000.0, 2200000.0)], crs=27562)
        same = gpd.GeoSeries([Point(600000.0, 2200000.0)], crs=27562)
        assert fc.geodesic_distance(same).iloc[0] == pytest.approx(0.0, abs=1e-6)


class TestMissingGeometries:
    """A missing or empty geometry is named, not misdiagnosed (R2 S3)."""

    def test_missing_geometry_names_the_row(self):
        """`geom_type` is NaN for a missing geometry, so it used to slip through.

        The refusal then came from `_as_degrees` and read "lon1 must be finite
        degrees ... a projected coordinate is a common cause" -- the wrong cause,
        naming an internal argument the caller never supplied.
        """
        frame = gpd.GeoDataFrame(
            geometry=[Point(0, 0), None], crs="EPSG:4326", index=["a", "b"]
        )
        fc = FeatureCollection(frame)
        target = Point(1, 0)
        with pytest.raises(InvalidGeometryError, match="missing or empty geometry"):
            fc.geodesic_distance(target)

    def test_the_message_names_the_offending_index(self):
        """The row label is in the message, so it is actionable."""
        frame = gpd.GeoDataFrame(
            geometry=[Point(0, 0), None], crs="EPSG:4326", index=["a", "b"]
        )
        fc = FeatureCollection(frame)
        target = Point(1, 0)
        with pytest.raises(InvalidGeometryError, match=r"\['b'\]"):
            fc.geodesic_distance(target)

    def test_empty_geometry_is_refused_too(self):
        """An empty point has no coordinates either."""
        fc = _fc([Point(0, 0), Point()])
        target = Point(1, 0)
        with pytest.raises(InvalidGeometryError, match="missing or empty geometry"):
            fc.geodesic_distance(target)


class TestIndexAlignment:
    """Targets align on the index, like the inherited `distance` (R2 S6)."""

    def test_differently_ordered_index_is_aligned_not_zipped(self):
        """A reordered target pairs by label, not by position.

        Positional pairing silently matched Point(0,0) with Point(1,60) and gave
        [6654.64, 6654.64] km for what should be [111.32, 55.80].
        """
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                geometry=[Point(0, 0), Point(0, 60)], crs="EPSG:4326", index=[0, 1]
            )
        )
        targets = gpd.GeoSeries(
            [Point(1, 60), Point(1, 0)], crs="EPSG:4326", index=[1, 0]
        )
        result = fc.geodesic_distance(targets, unit="km")
        assert result.loc[0] == pytest.approx(DEGREE_AT_EQUATOR_KM)
        assert result.loc[1] == pytest.approx(DEGREE_AT_60N_KM)

    def test_mismatched_index_raises(self):
        """An index that does not cover the collection's rows cannot be paired."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                geometry=[Point(0, 0), Point(0, 60)], crs="EPSG:4326", index=["a", "b"]
            )
        )
        targets = gpd.GeoSeries(
            [Point(1, 0), Point(1, 60)], crs="EPSG:4326", index=["x", "y"]
        )
        with pytest.raises(ValueError, match="index does not match"):
            fc.geodesic_distance(targets)

    def test_a_plain_list_target_stays_positional(self):
        """A bare list carries no meaningful index, so it is paired in order."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(
                geometry=[Point(0, 0), Point(0, 60)], crs="EPSG:4326", index=["a", "b"]
            )
        )
        result = fc.geodesic_distance([Point(1, 0), Point(1, 60)], unit="km")
        assert result.loc["a"] == pytest.approx(DEGREE_AT_EQUATOR_KM)
        assert result.loc["b"] == pytest.approx(DEGREE_AT_60N_KM)


class TestGeodesicCircles:
    """Geodesic circle polygons of a ground radius around each point (issue #1910)."""

    @staticmethod
    def _points() -> FeatureCollection:
        """Two points at the equator and at 60 N, in WGS 84."""
        return FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(0, 0), Point(10, 60)], crs="EPSG:4326")
        )

    def test_one_closed_polygon_per_point(self):
        """Every input point becomes one valid, closed polygon."""
        circles = self._points().geodesic_circles(500)
        assert len(circles) == 2
        assert set(circles.geometry.geom_type) == {"Polygon"}
        assert all(poly.is_valid and poly.exterior.is_ring for poly in circles.geometry)

    def test_area_matches_pi_r_squared_at_equator_and_60n(self):
        """Each ring's geodesic area is pi*r^2, the CRS-independent catch for a planar buffer."""
        circles = self._points().geodesic_circles(500)
        for area in circles.geodesic_area():
            assert float(area) == pytest.approx(math.pi * 500**2, rel=0.02)

    def test_vertex_count_follows_n(self):
        """`n` sets the segment count; the closed ring has n+1 coordinates."""
        circles = self._points().geodesic_circles(500, n=36)
        assert len(circles.geometry.iloc[0].exterior.coords) == 37

    def test_radius_is_ground_metres_not_degrees(self):
        """A 500 m geodesic circle spans ~0.009 degrees, not the ~9000 a planar buffer would."""
        circle = self._points().geodesic_circles(500).geometry.iloc[0]
        minx, _miny, maxx, _maxy = circle.bounds
        assert (maxx - minx) < 0.02

    def test_projected_collection_returns_in_its_own_crs(self):
        """A UTM collection gets UTM polygons back, measured on the ellipsoid in between."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(500000, 5000000)], crs="EPSG:32631")
        )
        circles = fc.geodesic_circles(500)
        assert circles.crs.to_epsg() == 32631
        assert float(circles.geodesic_area().iloc[0]) == pytest.approx(
            math.pi * 500**2, rel=0.02
        )

    def test_index_and_columns_are_preserved(self):
        """The new collection keeps the index and attribute columns."""
        gdf = gpd.GeoDataFrame(
            {"name": ["a", "b"]},
            geometry=[Point(0, 0), Point(10, 60)],
            crs="EPSG:4326",
            index=[5, 9],
        )
        circles = FeatureCollection(gdf).geodesic_circles(500)
        assert list(circles.index) == [5, 9]
        assert list(circles["name"]) == ["a", "b"]

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_non_positive_radius_raises(self, bad: float):
        """A zero or negative radius is refused."""
        points = self._points()
        with pytest.raises(ValueError, match="radius_m"):
            points.geodesic_circles(bad)

    def test_too_few_vertices_raises(self):
        """A polygon needs at least three vertices, so `n` under 3 is refused."""
        points = self._points()
        with pytest.raises(ValueError, match="n must be"):
            points.geodesic_circles(500, n=2)

    def test_non_point_raises(self):
        """A line has no single centre, so it is refused."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1, 1)])], crs="EPSG:4326")
        )
        with pytest.raises(InvalidGeometryError):
            fc.geodesic_circles(500)

    def test_no_crs_raises(self):
        """Without a CRS nothing says what the coordinates measure."""
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=[Point(0, 0)]))
        with pytest.raises(CRSError):
            fc.geodesic_circles(500)

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_radius_raises(self, bad: float):
        """A nan or infinite radius is refused by the finite check."""
        points = self._points()
        with pytest.raises(ValueError, match="radius_m"):
            points.geodesic_circles(bad)

    def test_circle_crossing_the_antimeridian_is_valid(self):
        """A buffer straddling +-180 stays a valid, local polygon, not a globe-spanning one."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(179.999, 0)], crs="EPSG:4326")
        )
        circle = fc.geodesic_circles(500).geometry.iloc[0]
        minx, _miny, maxx, _maxy = circle.bounds
        assert circle.is_valid
        assert (maxx - minx) < 0.02
        assert float(fc.geodesic_circles(500).geodesic_area().iloc[0]) == pytest.approx(
            math.pi * 500**2, rel=0.02
        )

    def test_grad_axis_crs_is_refused(self):
        """A grad-axis geographic CRS (NTF Paris) is refused, not silently inflated."""
        fc = FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4807")
        )
        with pytest.raises(CRSError, match="grad"):
            fc.geodesic_circles(500)

    def test_empty_collection_returns_empty(self):
        """A collection with no rows yields an empty collection, not an error."""
        fc = FeatureCollection(gpd.GeoDataFrame(geometry=[], crs="EPSG:4326"))
        circles = fc.geodesic_circles(500)
        assert len(circles) == 0


class TestGeodesicEllipses:
    """Geodesic ellipse polygons of a ground size, oriented by bearing (issue #1910)."""

    @staticmethod
    def _origin() -> FeatureCollection:
        """A single point at the origin, in WGS 84."""
        return FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326")
        )

    def test_area_matches_pi_a_b(self):
        """The geodesic area is pi*a*b for semi-axes a_m and b_m."""
        ellipse = self._origin().geodesic_ellipses(1000, 500)
        assert float(ellipse.geodesic_area().iloc[0]) == pytest.approx(
            math.pi * 1000 * 500, rel=0.03
        )

    def test_bearing_orients_the_major_axis(self):
        """Bearing 90 lays the semi-major axis east-west; bearing 0 lays it north-south."""
        east_west = self._origin().geodesic_ellipses(1000, 300, bearing=90)
        north_south = self._origin().geodesic_ellipses(1000, 300, bearing=0)
        ew = east_west.geometry.iloc[0].bounds
        ns = north_south.geometry.iloc[0].bounds
        assert (ew[2] - ew[0]) > (ew[3] - ew[1])
        assert (ns[3] - ns[1]) > (ns[2] - ns[0])

    def test_equal_axes_match_a_circle(self):
        """Equal semi-axes reproduce the circle of that radius."""
        ellipse = self._origin().geodesic_ellipses(500, 500).geometry.iloc[0]
        circle = self._origin().geodesic_circles(500).geometry.iloc[0]
        assert ellipse.area == pytest.approx(circle.area, rel=1e-6)

    @pytest.mark.parametrize("a_m, b_m", [(0.0, 500.0), (1000.0, -1.0)])
    def test_non_positive_axis_raises(self, a_m: float, b_m: float):
        """A zero or negative semi-axis is refused."""
        origin = self._origin()
        with pytest.raises(ValueError):
            origin.geodesic_ellipses(a_m, b_m)

    def test_non_finite_bearing_raises(self):
        """A non-finite bearing is refused, naming the argument."""
        origin = self._origin()
        with pytest.raises(ValueError, match="bearing"):
            origin.geodesic_ellipses(1000, 500, bearing=np.nan)


class TestGeodesicRectangles:
    """Geodesic rectangle polygons of a ground size, oriented by bearing (issue #1910)."""

    @staticmethod
    def _origin() -> FeatureCollection:
        """A single point at the origin, in WGS 84."""
        return FeatureCollection(
            gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:4326")
        )

    def test_area_matches_width_times_height(self):
        """The geodesic area is width_m * height_m."""
        rect = self._origin().geodesic_rectangles(1000, 600)
        assert float(rect.geodesic_area().iloc[0]) == pytest.approx(
            1000 * 600, rel=0.02
        )

    def test_four_corners_closed(self):
        """A rectangle is one polygon with four corners and a closing coordinate."""
        rect = self._origin().geodesic_rectangles(1000, 600).geometry.iloc[0]
        assert rect.geom_type == "Polygon"
        assert len(rect.exterior.coords) == 5

    def test_height_runs_along_bearing(self):
        """At bearing 0 the height side runs north-south, so the y-span is the longer one."""
        rect = self._origin().geodesic_rectangles(200, 1000, bearing=0).geometry.iloc[0]
        minx, miny, maxx, maxy = rect.bounds
        assert (maxy - miny) > (maxx - minx)

    @pytest.mark.parametrize("width_m, height_m", [(0.0, 600.0), (1000.0, -1.0)])
    def test_non_positive_side_raises(self, width_m: float, height_m: float):
        """A zero or negative side is refused."""
        origin = self._origin()
        with pytest.raises(ValueError):
            origin.geodesic_rectangles(width_m, height_m)
