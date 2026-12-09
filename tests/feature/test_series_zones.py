"""`zone` -- the third location kind, for an area-aggregate (issue #1778).

A catchment polygon's area-mean is neither a point sample (`station`) nor a quantity integrated
across a line (`cross_section`). Extracting a series over polygon zones needs a kind of its own,
rather than filing polygons under `stations` and loosening what a station means.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from pyramids.feature import FeatureCollection
from pyramids.feature.series import (
    CROSS_SECTION,
    LOCATIONS,
    STATION,
    ZONE,
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
)


def _zones(n: int = 2) -> FeatureCollection:
    """``n`` named square polygons."""
    frame = gpd.GeoDataFrame(
        {"name": [f"c{i}" for i in range(n)]},
        geometry=[
            Polygon([(i, i), (i + 1, i), (i + 1, i + 1), (i, i + 1)]) for i in range(n)
        ],
        crs=4326,
    )
    return FeatureCollection(frame)


def _points(n: int = 3) -> FeatureCollection:
    """``n`` named points."""
    collection = FeatureCollection.from_xyz(
        [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
    )
    collection["name"] = [f"g{i}" for i in range(n)]
    return collection


def _variable(name: str, location: str, shape: tuple[int, ...]) -> SamplingVariable:
    """A zero-filled variable of ``shape`` on ``location``."""
    return SamplingVariable(
        name=name, location=location, shape=shape, _data=np.zeros(shape)
    )


class TestZoneIsAThirdKind:
    """The vocabulary itself."""

    def test_zone_is_in_the_closed_vocabulary(self):
        """`location` stays a closed set; `zone` joins it rather than widening `station`."""
        assert ZONE == "zone", ZONE
        assert LOCATIONS == (STATION, CROSS_SECTION, ZONE), LOCATIONS

    def test_a_zone_only_dataset_is_valid(self):
        """Zones alone are a complete dataset -- no station is required."""
        dataset = SamplingDataset(
            stations=None,
            cross_sections=None,
            zones=_zones(),
            variables={"rain": _variable("rain", ZONE, (4, 2))},
            axis=SeriesAxis(values=np.arange(4.0)),
            crs_wkt=_zones().crs.to_wkt(),
        )
        assert dataset.n_zone == 2, dataset.n_zone
        assert dataset.zone_names == ["c0", "c1"], dataset.zone_names
        assert dataset.n_station == 0, dataset.n_station

    def test_all_three_groups_absent_is_still_refused(self):
        """The invariant widens from two groups to three; it does not disappear."""
        with pytest.raises(ValueError, match="at least one location group"):
            SamplingDataset(
                stations=None,
                cross_sections=None,
                zones=None,
                variables={},
                axis=SeriesAxis(values=np.arange(2.0)),
            )

    def test_the_refusal_names_all_three(self):
        """A caller who passed only `zones=None` needs to see zones in the message."""
        with pytest.raises(ValueError, match="zones"):
            SamplingDataset(
                stations=None,
                cross_sections=None,
                zones=None,
                variables={},
                axis=SeriesAxis(values=np.arange(2.0)),
            )

    def test_a_variable_on_an_absent_zone_group_is_refused(self):
        """The existing per-variable check must cover the new kind too."""
        stations = _points()
        variables = {"rain": _variable("rain", ZONE, (4, 2))}
        axis = SeriesAxis(values=np.arange(4.0))
        with pytest.raises(ValueError, match="no 'zone' group"):
            SamplingDataset(
                stations=stations,
                cross_sections=None,
                zones=None,
                variables=variables,
                axis=axis,
            )

    def test_a_zone_variable_must_match_the_zone_count(self):
        """A 3-wide variable against 2 zones would attribute values to the wrong catchment."""
        zones = _zones(2)
        variables = {"rain": _variable("rain", ZONE, (4, 3))}
        axis = SeriesAxis(values=np.arange(4.0))
        with pytest.raises(ValueError, match="zones but the dataset has 2"):
            SamplingDataset(
                stations=None,
                cross_sections=None,
                zones=zones,
                variables=variables,
                axis=axis,
            )


class TestZonesAlongsideTheOtherKinds:
    """Three groups in one dataset, with independent counts."""

    @staticmethod
    def _mixed() -> SamplingDataset:
        """3 stations, 2 cross-sections and 2 zones, each with its own variable."""
        sections = gpd.GeoDataFrame(
            {"name": ["x0", "x1"]},
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(2, 2), (3, 3)])],
            crs=4326,
        )
        return SamplingDataset(
            stations=_points(3),
            cross_sections=FeatureCollection(sections),
            zones=_zones(2),
            variables={
                "wl": _variable("wl", STATION, (4, 3)),
                "q": _variable("q", CROSS_SECTION, (4, 2)),
                "rain": _variable("rain", ZONE, (4, 2)),
            },
            axis=SeriesAxis(values=np.arange(4.0)),
            crs_wkt=_points().crs.to_wkt(),
        )

    def test_the_three_counts_are_independent(self):
        """Nothing couples the group sizes to each other."""
        dataset = self._mixed()
        assert (dataset.n_station, dataset.n_section, dataset.n_zone) == (3, 2, 2)

    def test_a_name_selection_needs_a_kind_when_three_groups_are_present(self):
        """A station, a section and a zone may all share a name."""
        dataset = self._mixed()
        with pytest.raises(ValueError, match="pass `kind=`"):
            dataset.sel(names=["c0"])

    def test_selecting_zones_by_name_keeps_only_the_zone_group(self):
        """Narrowing to zones drops the other two and their variables."""
        picked = self._mixed().sel(names=["c1"], kind=ZONE)
        assert picked.n_zone == 1, picked.n_zone
        assert picked.n_station == 0, picked.n_station
        assert picked.n_section == 0, picked.n_section
        assert list(picked.variables) == ["rain"], list(picked.variables)

    def test_to_feature_collection_keeps_polygon_geometry(self):
        """A zone's geometry is an area and must survive the export as one."""
        collection = self._mixed().to_feature_collection(ZONE, reducer=np.mean)
        assert collection.geometry.geom_type.unique().tolist() == ["Polygon"]
        assert "rain" in collection.columns, list(collection.columns)

    def test_to_crs_reprojects_all_three_groups(self):
        """A hand-written field list that forgot zones would silently drop them."""
        moved = self._mixed().to_crs(3857)
        assert moved.n_zone == 2, moved.n_zone
        assert moved.epsg == 3857, moved.epsg
        assert moved.zone_names == ["c0", "c1"], moved.zone_names

    def test_bounds_covers_the_zone_group_too(self):
        """`bounds` unions every present group, so a new kind must be in the union."""
        dataset = self._mixed()
        assert dataset.bounds[0] <= 0.0, dataset.bounds

    def test_a_per_location_axis_cannot_serve_three_groups(self):
        """The two-group refusal becomes a three-group refusal, not a loophole."""
        stations = _points(3)
        zones = _zones(3)
        variables = {"rain": _variable("rain", ZONE, (6,))}
        axis = SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1]))
        with pytest.raises(
            ValueError, match="two independent groups|independent groups"
        ):
            SamplingDataset(
                stations=stations,
                cross_sections=None,
                zones=zones,
                variables=variables,
                axis=axis,
            )
