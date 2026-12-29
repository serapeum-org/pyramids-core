"""Tests for :mod:`pyramids.feature.series` -- the sampling data model (issue #1758).

Fixtures here are deliberately **asymmetric**: ``n_station``, ``n_section`` and the axis length are
all different, and every station carries a distinct value. A symmetric fixture (3 stations, 3 steps,
equal values) passes just as happily when the value table is transposed or offset by one station,
which is precisely the defect class the constructor invariants exist to catch.
"""

import geopandas as gpd
import numpy as np
import pytest
from pyproj import CRS
from shapely.geometry import LineString

from pyramids.base.vertical import LayerCoordinate
from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis

N_TIME = 5
N_STATION = 3
N_SECTION = 2


def _stations(crs=4326) -> FeatureCollection:
    """Three named point gauges, at distinct coordinates."""
    collection = FeatureCollection.from_xyz(
        [0.0, 1.0, 2.0], [10.0, 11.0, 12.0], crs=crs
    )
    collection["name"] = ["gauge_a", "gauge_b", "gauge_c"]
    return collection


def _sections(crs=4326) -> FeatureCollection:
    """Two named polyline cross-sections."""
    frame = gpd.GeoDataFrame(
        {"name": ["weir", "outlet"]},
        geometry=[LineString([(0, 0), (0, 1)]), LineString([(5, 0), (5, 1)])],
        crs=crs,
    )
    return FeatureCollection(frame)


def _axis() -> SeriesAxis:
    """A five-step shared time axis."""
    return SeriesAxis(values=np.arange(N_TIME, dtype="float64"), name="time")


def _waterlevel() -> SamplingVariable:
    """A station-located variable whose every column is distinguishable.

    Column ``j`` holds ``100 * j + step``, so a transposed or shifted table cannot match.
    """
    data = np.array(
        [
            [100.0 * station + step for station in range(N_STATION)]
            for step in range(N_TIME)
        ]
    )
    return SamplingVariable(
        name="waterlevel",
        location="station",
        shape=(N_TIME, N_STATION),
        units="m",
        standard_name="sea_surface_height",
        _data=data,
    )


def _discharge() -> SamplingVariable:
    """A cross-section-located variable, integrated flux rather than a point sample."""
    data = np.array(
        [
            [1000.0 * section + step for section in range(N_SECTION)]
            for step in range(N_TIME)
        ]
    )
    return SamplingVariable(
        name="discharge",
        location="cross_section",
        shape=(N_TIME, N_SECTION),
        units="m3 s-1",
        _data=data,
    )


def _dataset(**overrides) -> SamplingDataset:
    """A dataset carrying both location kinds, with keyword overrides for refusal tests."""
    kwargs = {
        "stations": _stations(),
        "cross_sections": _sections(),
        "variables": {"waterlevel": _waterlevel(), "discharge": _discharge()},
        "axis": _axis(),
        "crs_wkt": _stations().crs.to_wkt(),
    }
    kwargs.update(overrides)
    return SamplingDataset(**kwargs)


class TestItHoldsBothLocationKinds:
    """The headline capability: one container, two genuinely different location kinds (#1758)."""

    def test_a_dataset_carries_stations_and_cross_sections_at_once(self):
        """A single history file holds both against one shared axis, so one object must too.

        Splitting them into two objects would duplicate the axis, the CRS and the global
        attributes, and make a driver hand back a pair that has to be kept in step.
        """
        dataset = _dataset()
        assert dataset.n_station == N_STATION, dataset.n_station
        assert dataset.n_section == N_SECTION, dataset.n_section

    def test_the_two_groups_have_independent_counts(self):
        """``n_station`` and ``n_section`` are unrelated, which is why one table cannot hold both."""
        dataset = _dataset()
        assert dataset.n_station != dataset.n_section, (
            "the fixture stopped being asymmetric"
        )

    def test_station_and_section_names_are_readable(self):
        """Selecting by name is the thing a nodes-only ``Mesh2d`` cannot do, so names are modelled."""
        dataset = _dataset()
        assert dataset.station_names == ["gauge_a", "gauge_b", "gauge_c"], (
            dataset.station_names
        )
        assert dataset.section_names == ["weir", "outlet"], dataset.section_names

    def test_a_station_only_dataset_is_valid(self):
        """Cross-sections are optional -- plenty of files carry gauges and nothing else."""
        dataset = _dataset(cross_sections=None, variables={"waterlevel": _waterlevel()})
        assert dataset.n_section == 0, dataset.n_section
        assert dataset.cross_sections is None

    def test_a_section_only_dataset_is_valid(self):
        """And the mirror case: sections with no gauges."""
        dataset = _dataset(stations=None, variables={"discharge": _discharge()})
        assert dataset.n_station == 0, dataset.n_station
        assert dataset.stations is None


class TestVariableAccess:
    """Variables are reached by name and carry their own metadata."""

    def test_a_variable_is_reached_by_name(self):
        """``dataset[name]`` returns the variable, not a bare array -- units survive."""
        dataset = _dataset()
        variable = dataset["waterlevel"]
        assert variable.units == "m", variable.units
        assert variable.shape == (N_TIME, N_STATION), variable.shape

    def test_membership_is_testable(self):
        """``in`` works, so a caller can probe without catching KeyError."""
        dataset = _dataset()
        assert "waterlevel" in dataset
        assert "nonexistent" not in dataset

    def test_variable_names_are_listed(self):
        """Both kinds' variables live in one namespace."""
        dataset = _dataset()
        assert sorted(dataset.variable_names) == ["discharge", "waterlevel"]

    def test_an_unknown_variable_name_is_refused_by_name(self):
        """The message has to say what was asked for, or a typo is unfindable."""
        dataset = _dataset()
        with pytest.raises(KeyError, match="nonexistent"):
            _ = dataset["nonexistent"]

    def test_a_lazy_variable_defers_its_read_until_touched(self):
        """Geometry and the axis load eagerly; a 50k-step table should not.

        The loader counter proves the deferral rather than assuming it: constructing must not
        call it, and the first ``.data`` access must.
        """
        calls = []
        expected = np.zeros((N_TIME, N_STATION))

        def loader():
            calls.append(1)
            return expected

        variable = SamplingVariable(
            name="lazy", location="station", shape=(N_TIME, N_STATION), _loader=loader
        )
        _dataset(variables={"lazy": variable})
        assert calls == [], "constructing the dataset read the values"
        np.testing.assert_array_equal(variable.data, expected)
        assert calls == [1], "the loader did not fire exactly once on first access"


class TestTheConstructorRefusesMeaninglessStates:
    """Five states are representable and meaningless; each is refused where it is cheap to catch.

    The type is handed to downstream code that cannot re-check these, so a silent accept turns
    into a wrong answer much later. Each test here fails if its guard is removed.
    """

    def test_a_dataset_with_neither_group_is_refused(self):
        """With no stations and no sections there is nowhere for a value to live."""
        axis_arg = _axis()
        with pytest.raises(ValueError, match="at least one"):
            SamplingDataset(
                stations=None, cross_sections=None, variables={}, axis=axis_arg
            )

    def test_a_variable_naming_an_absent_group_is_refused(self):
        """``location='cross_section'`` with no cross-sections is unsatisfiable.

        The assertion pins the *absent-group* wording, not just the variable name. Matching the
        name alone passed with this guard disabled: the call then fell through to the
        location-count check, whose message also names the variable, so the test could not tell
        the two guards apart. Measured -- mutating the guard away left all 22 tests green.
        """
        variables = {"discharge": _discharge()}
        stations_arg = _stations()
        axis_arg = _axis()
        with pytest.raises(ValueError, match=r"has no 'cross_section' group"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=None,
                variables=variables,
                axis=axis_arg,
            )

    def test_a_variable_with_an_unknown_location_is_refused(self):
        """``location`` is a closed two-value set, not an open vocabulary."""
        variable = SamplingVariable(
            name="odd",
            location="structure",
            shape=(N_TIME, 1),
            _data=np.zeros((N_TIME, 1)),
        )
        with pytest.raises(ValueError, match="structure"):
            _dataset(variables={"odd": variable})

    def test_an_axis_length_mismatch_is_refused(self):
        """``shape[0]`` must equal the axis length, or every slice is silently wrong."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME + 1, N_STATION),
            _data=np.zeros((N_TIME + 1, N_STATION)),
        )
        with pytest.raises(ValueError, match="axis"):
            _dataset(variables={"waterlevel": variable})

    def test_a_location_count_mismatch_is_refused(self):
        """The defect that bites hardest: a 3-station file with a 4-column table.

        Left unchecked it reads fine and every value is attributed to the wrong gauge from there
        on -- no exception, no warning, and the numbers look plausible.
        """
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION + 1),
            _data=np.zeros((N_TIME, N_STATION + 1)),
        )
        with pytest.raises(ValueError, match="station"):
            _dataset(variables={"waterlevel": variable})

    def test_the_count_mismatch_message_names_both_numbers(self):
        """The caller cannot fix a mapping the message does not quantify."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION + 1),
            _data=np.zeros((N_TIME, N_STATION + 1)),
        )
        with pytest.raises(ValueError) as excinfo:
            _dataset(variables={"waterlevel": variable})
        message = str(excinfo.value)
        assert "4" in message, message
        assert "3" in message, message

    def test_a_crs_disagreement_is_refused(self):
        """One file has one CRS, so two groups read from it cannot legitimately differ."""
        sections = _sections(crs=3857)
        with pytest.raises(ValueError, match="(?i)crs"):
            _dataset(cross_sections=sections)

    def test_two_crss_without_a_code_disagree(self):
        """That neither has a code does not make them one CRS."""
        here, there = (
            CRS.from_proj4(f"+proj=tmerc +lat_0=10 +lon_0={east} +ellps=GRS80 +units=m")
            for east in (20, 21)
        )
        assert here.to_epsg() is there.to_epsg() is None
        groups = {"stations": _stations(here), "cross_sections": _sections(there)}
        with pytest.raises(ValueError, match="CRSs disagree"):
            _dataset(**groups, crs_wkt=None)

    def test_a_crs_in_the_text_of_esri_agrees_with_itself(self):
        """The CRS of a shapefile has a code as read, and none in the WKT written from it."""
        esri = CRS.from_wkt(CRS.from_epsg(20016).to_wkt("WKT1_ESRI"))
        assert (esri.to_epsg(), CRS.from_wkt(esri.to_wkt()).to_epsg()) == (20016, None)
        groups = {"stations": _stations(esri), "cross_sections": _sections(esri)}
        dataset = _dataset(**groups, crs_wkt=esri.to_wkt())
        assert dataset.stations.crs == dataset.cross_sections.crs == esri
        assert dataset.epsg == 20016

    def test_two_spellings_of_a_code_agree(self):
        """ESRI has the easting first and EPSG the northing, and both are the code 20016."""
        esri = CRS.from_epsg(20016).to_wkt("WKT1_ESRI")
        groups = {"stations": _stations(20016), "cross_sections": _sections(esri)}
        assert _dataset(**groups, crs_wkt=esri).stations.crs.to_epsg() == 20016

    def test_two_spellings_of_a_code_still_agree_after_a_selection(self):
        """A selection builds a new dataset from the stored WKT, which has lost the code."""
        esri = CRS.from_wkt(CRS.from_epsg(20016).to_wkt("WKT1_ESRI"))
        groups = {"stations": _stations(esri), "cross_sections": _sections(20016)}
        assert _dataset(**groups, crs_wkt=None).isel(axis=[0]).epsg == 20016

    def test_a_group_without_a_name_column_is_refused(self):
        """Names are part of the model -- selection by name is the headline capability.

        A group with no ``name`` column cannot answer ``sel(names=...)``, so it is refused at
        construction rather than failing later at the point of use.
        """
        nameless = FeatureCollection.from_xyz(
            [0.0, 1.0, 2.0], [10.0, 11.0, 12.0], crs=4326
        )
        with pytest.raises(ValueError, match="(?i)name"):
            _dataset(stations=nameless)

    def test_an_active_mask_of_the_wrong_shape_is_refused(self):
        """A mask that does not match its data would blank the wrong elements."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION),
            _data=np.zeros((N_TIME, N_STATION)),
            active=np.ones((N_TIME, N_STATION + 1), dtype=bool),
        )
        with pytest.raises(ValueError, match="(?i)active"):
            _dataset(variables={"waterlevel": variable})


class TestAxisAndCrsSurface:
    """The axis is named but not required to be time, and CRS comes from one authority."""

    def test_the_axis_is_reachable_with_its_name(self):
        """``axis_name`` defaults to time but the type does not require it."""
        dataset = _dataset()
        assert dataset.axis_name == "time", dataset.axis_name
        np.testing.assert_array_equal(dataset.axis, np.arange(N_TIME, dtype="float64"))

    def test_a_non_time_axis_is_accepted(self):
        """A band axis is why the parameter is not called ``time``.

        ``Dataset`` has no time property -- its leading axis is bands -- so a time-only
        parameter would need a breaking rename the moment it becomes a producer.
        """
        axis = SeriesAxis(values=np.arange(N_TIME), name="band")
        dataset = _dataset(axis=axis)
        assert dataset.axis_name == "band", dataset.axis_name

    def test_the_epsg_comes_from_the_dataset_crs(self):
        """One authority, so there is no question which of three sources wins."""
        dataset = _dataset()
        assert dataset.epsg == 4326, dataset.epsg


class TestSelectingByName:
    """Selecting a location by name is the capability a nodes-only mesh cannot offer (#1758)."""

    def test_a_single_station_is_selected_by_name(self):
        """The returned values must be that station's column, not a neighbour's.

        The fixture puts ``100 * j + step`` in column ``j``, so picking ``gauge_b`` (j=1) must
        yield ``[100, 101, 102, 103, 104]``. An off-by-one selection yields the 0 or 200 series
        and is immediately visible.
        """
        dataset = _dataset()
        picked = dataset.sel(kind="station", names=["gauge_b"])
        assert picked.station_names == ["gauge_b"], picked.station_names
        np.testing.assert_array_equal(
            picked["waterlevel"].data,
            np.array([[100.0], [101.0], [102.0], [103.0], [104.0]]),
        )

    def test_selecting_several_names_preserves_the_order_asked_for(self):
        """Reordering matters: a caller asking c,a must not get a,c back.

        A selection that silently sorted would misalign every downstream label.
        """
        dataset = _dataset()
        picked = dataset.sel(kind="station", names=["gauge_c", "gauge_a"])
        assert picked.station_names == ["gauge_c", "gauge_a"], picked.station_names
        np.testing.assert_array_equal(
            picked["waterlevel"].data[0], np.array([200.0, 0.0])
        )

    def test_selecting_a_cross_section_keeps_it_a_polyline(self):
        """A section must not degrade to a point on the way through selection."""
        dataset = _dataset()
        picked = dataset.sel(kind="cross_section", names=["outlet"])
        assert picked.section_names == ["outlet"], picked.section_names
        assert sorted(set(picked.cross_sections.geometry.geom_type)) == ["LineString"]

    def test_selecting_one_kind_drops_the_other_kinds_variables(self):
        """Keeping a station variable on a section-only result would break invariant 2."""
        dataset = _dataset()
        picked = dataset.sel(kind="station", names=["gauge_a"])
        assert picked.variable_names == ["waterlevel"], picked.variable_names
        assert picked.n_section == 0, picked.n_section

    def test_an_unknown_name_is_refused_and_listed(self):
        """A typo has to be findable, so the message names what was asked and what exists."""
        dataset = _dataset()
        with pytest.raises(KeyError, match="gauge_z"):
            dataset.sel(kind="station", names=["gauge_z"])

    def test_the_kind_is_required_when_both_groups_are_present(self):
        """A station and a cross-section may legitimately share a name.

        Guessing would silently pick one of two different locations, so the caller must say which
        group they mean whenever both exist.
        """
        dataset = _dataset()
        with pytest.raises(ValueError, match="(?i)kind"):
            dataset.sel(names=["gauge_a"])

    def test_the_kind_is_optional_when_only_one_group_exists(self):
        """With one group there is nothing to disambiguate, so requiring it would be noise."""
        dataset = _dataset(cross_sections=None, variables={"waterlevel": _waterlevel()})
        picked = dataset.sel(names=["gauge_a"])
        assert picked.station_names == ["gauge_a"], picked.station_names


class TestSelectingAlongTheAxis:
    """Axis selection is positional (``isel``) or by value (``sel``)."""

    def test_isel_takes_a_positional_slice_of_the_axis(self):
        """Values and the axis must stay in step -- slicing one without the other misaligns."""
        dataset = _dataset()
        picked = dataset.isel(axis=slice(1, 3))
        np.testing.assert_array_equal(picked.axis, np.array([1.0, 2.0]))
        np.testing.assert_array_equal(
            picked["waterlevel"].data[:, 0], np.array([1.0, 2.0])
        )

    def test_isel_accepts_an_index_list(self):
        """Non-contiguous steps are a normal ask (every tenth step, say)."""
        dataset = _dataset()
        picked = dataset.isel(axis=[0, 4])
        np.testing.assert_array_equal(picked.axis, np.array([0.0, 4.0]))
        assert picked["waterlevel"].shape == (2, N_STATION), picked["waterlevel"].shape

    def test_sel_selects_axis_steps_by_value(self):
        """A caller holding timestamps should not have to convert them to positions first."""
        dataset = _dataset()
        picked = dataset.sel(axis=[2.0, 3.0])
        np.testing.assert_array_equal(picked.axis, np.array([2.0, 3.0]))

    def test_an_axis_value_that_is_absent_is_refused(self):
        """Silently dropping an unmatched value would return a shorter series than asked for."""
        dataset = _dataset()
        with pytest.raises(KeyError, match="99"):
            dataset.sel(axis=[99.0])

    def test_the_variable_shape_is_updated_to_match_the_selection(self):
        """``shape`` is part of the contract the invariants check, so it must track the data."""
        dataset = _dataset()
        picked = dataset.isel(axis=slice(0, 2))
        assert picked["waterlevel"].shape == (2, N_STATION), picked["waterlevel"].shape
        assert picked["discharge"].shape == (2, N_SECTION), picked["discharge"].shape


class TestReducingToVector:
    """Collapsing the axis is lossy, so the caller names how -- never a silent default."""

    def test_to_feature_collection_requires_a_reducer_for_a_multi_step_axis(self):
        """A GeoDataFrame holds one scalar per row, so a five-step series cannot fit as-is.

        Picking a default (first? mean? last?) would quietly answer a different question than the
        caller asked, so the refusal is the feature.
        """
        dataset = _dataset()
        with pytest.raises(ValueError, match="(?i)reducer"):
            dataset.to_feature_collection("station")

    def test_to_feature_collection_applies_the_named_reducer(self):
        """``np.max`` over column j of ``100*j + step`` is ``100*j + 4``."""
        dataset = _dataset()
        collection = dataset.to_feature_collection("station", reducer=np.max)
        np.testing.assert_array_equal(
            np.asarray(collection["waterlevel"]), np.array([4.0, 104.0, 204.0])
        )

    def test_a_single_step_axis_needs_no_reducer(self):
        """With one step there is nothing to collapse, so demanding a reducer would be noise."""
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(1, N_STATION),
            _data=np.zeros((1, N_STATION)),
        )
        dataset = _dataset(
            axis=SeriesAxis(values=np.zeros(1)), variables={"waterlevel": variable}
        )
        collection = dataset.to_feature_collection("station")
        assert len(collection) == N_STATION, len(collection)

    def test_the_result_keeps_the_geometry_and_the_names(self):
        """A reduction is still a vector layer -- dropping geometry would make it a bare table."""
        dataset = _dataset()
        collection = dataset.to_feature_collection("station", reducer=np.mean)
        assert list(collection["name"]) == ["gauge_a", "gauge_b", "gauge_c"]
        assert sorted(set(collection.geometry.geom_type)) == ["Point"]

    def test_reducing_a_cross_section_group_keeps_the_lines(self):
        """The section's geometry is the line the flux crosses; a centroid would lose that."""
        dataset = _dataset()
        collection = dataset.to_feature_collection("cross_section", reducer=np.max)
        assert sorted(set(collection.geometry.geom_type)) == ["LineString"]


class TestReprojection:
    """``to_crs`` moves position only -- the measured values are not spatial."""

    def test_to_crs_moves_both_groups(self):
        """Reprojecting one group and not the other would put them in different spaces."""
        dataset = _dataset()
        moved = dataset.to_crs(3857)
        assert moved.epsg == 3857, moved.epsg
        assert moved.stations.crs.to_epsg() == 3857
        assert moved.cross_sections.crs.to_epsg() == 3857

    def test_to_crs_leaves_the_values_untouched(self):
        """A water level in metres does not change because the coordinates moved."""
        dataset = _dataset()
        moved = dataset.to_crs(3857)
        np.testing.assert_array_equal(
            moved["waterlevel"].data, dataset["waterlevel"].data
        )

    def test_to_crs_actually_changes_the_coordinates(self):
        """Without this the test above would pass for a to_crs that did nothing at all."""
        dataset = _dataset()
        moved = dataset.to_crs(3857)
        before = np.asarray(dataset.stations.geometry.x)
        after = np.asarray(moved.stations.geometry.x)
        assert not np.allclose(before, after), "to_crs did not move the geometry"


class TestBounds:
    """One extent covering every location of every kind."""

    def test_bounds_span_both_groups(self):
        """A bbox covering only the stations would clip the sections out of any later query.

        Stations run x 0..2; the sections sit at x 0 and x 5, so the union must reach 5.
        """
        dataset = _dataset()
        minx, miny, maxx, maxy = dataset.bounds
        assert (minx, maxx) == (0.0, 5.0), (minx, maxx)
        assert miny == 0.0, miny
        assert maxy == 12.0, maxy

    def test_bounds_of_a_single_group_dataset(self):
        """With one group the extent is just that group's."""
        dataset = _dataset(cross_sections=None, variables={"waterlevel": _waterlevel()})
        minx, _, maxx, _ = dataset.bounds
        assert (minx, maxx) == (0.0, 2.0), (minx, maxx)


class TestTheVerticalCoordinate:
    """A 3-D record at a gauge sits on ``n`` layers, and the layers need describing (#1758).

    ``LayerCoordinate`` is reused rather than reinvented. It had to move to
    :mod:`pyramids.base.vertical` to be reachable: ``feature`` sits *below* ``netcdf`` at runtime,
    so importing it from ``netcdf.ugrid`` would close an import cycle.
    """

    N_LAYER = 4

    def _layered(self) -> SamplingDataset:
        """Three gauges, five steps, four layers, with a CF vertical coordinate."""
        data = np.array(
            [
                [
                    [
                        100.0 * station + 10.0 * layer + step
                        for layer in range(self.N_LAYER)
                    ]
                    for station in range(N_STATION)
                ]
                for step in range(N_TIME)
            ]
        )
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, N_STATION, self.N_LAYER),
            units="1e-3",
            _data=data,
        )
        return _dataset(
            variables={"salinity": variable},
            layer_coordinate=LayerCoordinate(
                values=[-9.0, -6.0, -3.0, -1.0], standard_name="depth", units="m"
            ),
        )

    def test_a_layered_variable_is_accepted(self):
        """A ``(n_axis, n_location, n_layer)`` variable is valid, not a shape error.

        The location-count invariant checks ``shape[1]``, so it must look at the location axis and
        not simply reject anything that is not 2-D.
        """
        dataset = self._layered()
        assert dataset["salinity"].shape == (N_TIME, N_STATION, 4), dataset[
            "salinity"
        ].shape

    def test_the_layer_coordinate_is_carried(self):
        """Without it a reader knows a variable has four layers but not what depths they are."""
        dataset = self._layered()
        assert dataset.layer_coordinate is not None
        np.testing.assert_allclose(
            dataset.layer_coordinate.values, [-9.0, -6.0, -3.0, -1.0]
        )
        assert dataset.layer_coordinate.standard_name == "depth"

    def test_n_layer_reports_the_layer_count(self):
        """A caller slicing by depth needs the extent without reaching into a variable."""
        dataset = self._layered()
        assert dataset.n_layer == 4, dataset.n_layer

    def test_n_layer_is_none_without_a_vertical_coordinate(self):
        """A 2-D dataset has no layers at all, which is different from having zero."""
        dataset = _dataset()
        assert dataset.n_layer is None, dataset.n_layer

    def test_a_layer_count_that_disagrees_with_the_coordinate_is_refused(self):
        """Four layer values describing a three-layer variable mislabels every depth.

        This is the vertical twin of the location-count invariant: the numbers read back as
        plausible and every one is attributed to the wrong depth.
        """
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, N_STATION, 3),
            _data=np.zeros((N_TIME, N_STATION, 3)),
        )
        with pytest.raises(ValueError, match="(?i)layer"):
            _dataset(
                variables={"salinity": variable},
                layer_coordinate=LayerCoordinate(values=[-9.0, -6.0, -3.0, -1.0]),
            )

    def test_selection_keeps_the_layer_coordinate(self):
        """Selecting a gauge must not silently drop the depths its values sit on."""
        dataset = self._layered()
        picked = dataset.sel(kind="station", names=["gauge_b"])
        assert picked.n_layer == 4, picked.n_layer
        assert picked["salinity"].shape == (N_TIME, 1, 4), picked["salinity"].shape

    def test_layer_selection_takes_one_depth(self):
        """``isel(layer=...)`` reduces the vertical extent and the coordinate together."""
        dataset = self._layered()
        picked = dataset.isel(layer=[0, 1])
        assert picked.n_layer == 2, picked.n_layer
        np.testing.assert_allclose(picked.layer_coordinate.values, [-9.0, -6.0])
        assert picked["salinity"].shape == (N_TIME, N_STATION, 2), picked[
            "salinity"
        ].shape

    def test_the_canonical_and_legacy_import_paths_are_the_same_class(self):
        """The move kept ``pyramids.netcdf.ugrid.LayerCoordinate`` working, as a re-export."""
        from pyramids.base.vertical import LayerCoordinate as FromBase
        from pyramids.netcdf.ugrid import LayerCoordinate as FromUgrid
        from pyramids.netcdf.ugrid.models import LayerCoordinate as FromModels

        assert FromBase is FromUgrid is FromModels


class TestTheRemainingAccessorsAndRefusals:
    """Paths the behaviour-driven tests above left uncovered, each a real contract."""

    def test_has_data_source_reports_a_loader(self):
        """Callers decide whether to read a variable's values without forcing the read."""
        eager = SamplingVariable(
            name="v", location="station", shape=(1, 1), _data=np.zeros((1, 1))
        )
        lazy = SamplingVariable(
            name="v", location="station", shape=(1, 1), _loader=lambda: np.zeros((1, 1))
        )
        empty = SamplingVariable(name="v", location="station", shape=(1, 1))
        assert eager.has_data_source is True
        assert lazy.has_data_source is True
        assert empty.has_data_source is False, (
            "a metadata-only variable claims a source"
        )

    def test_file_name_is_carried_for_provenance(self):
        """A dataset read from disk must be able to say where it came from."""
        dataset = _dataset(file_name="gauges.nc")
        assert dataset.file_name == "gauges.nc", dataset.file_name

    def test_reduce_is_an_alias_for_to_feature_collection(self):
        """Same result, reducer-first, for the common "mean per gauge" call."""
        dataset = _dataset()
        np.testing.assert_allclose(
            np.asarray(dataset.reduce(how=np.max, kind="station")["waterlevel"]),
            np.asarray(
                dataset.to_feature_collection("station", reducer=np.max)["waterlevel"]
            ),
        )

    def test_an_unknown_kind_is_refused(self):
        """``kind`` is a closed set, so a typo must not be read as a missing group."""
        dataset = _dataset()
        with pytest.raises(ValueError, match="(?i)kind must be one of"):
            dataset.sel(kind="structure", names=["gauge_a"])

    def test_selecting_a_kind_the_dataset_lacks_is_refused(self):
        """Distinct from an unknown kind: the name is valid, the group is absent."""
        dataset = _dataset(cross_sections=None, variables={"waterlevel": _waterlevel()})
        with pytest.raises(ValueError, match="(?i)no 'cross_section' group"):
            dataset.sel(kind="cross_section", names=["weir"])

    def test_to_feature_collection_on_an_absent_kind_is_refused(self):
        """The same guard reached through the export path rather than selection."""
        dataset = _dataset(cross_sections=None, variables={"waterlevel": _waterlevel()})
        with pytest.raises(ValueError, match="(?i)no 'cross_section' group"):
            dataset.to_feature_collection("cross_section", reducer=np.max)

    def test_layer_selection_without_a_vertical_axis_is_refused(self):
        """Slicing layers on a 2-D dataset would silently return it unchanged."""
        dataset = _dataset()
        with pytest.raises(ValueError, match="(?i)no vertical axis"):
            dataset.isel(layer=[0])

    def test_layers_for_without_a_vertical_axis_is_refused(self):
        """There are no depths to report, and inventing some would be worse than refusing."""
        dataset = _dataset()
        with pytest.raises(ValueError, match="(?i)no vertical axis"):
            dataset.layers_for("gauge_a")

    def test_profile_for_without_ragged_layers_is_refused(self):
        """A uniform dataset has no per-location layer run to slice."""
        dataset = _dataset()
        with pytest.raises(ValueError, match="(?i)ragged_layers"):
            dataset.profile_for("gauge_a", "waterlevel")

    def test_layer_counts_repeats_the_count_for_a_uniform_dataset(self):
        """Every location has the same depth count, so the honest answer repeats it."""
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, N_STATION, 2),
            _data=np.zeros((N_TIME, N_STATION, 2)),
        )
        dataset = _dataset(
            cross_sections=None,
            variables={"salinity": variable},
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
        )
        np.testing.assert_array_equal(dataset.layer_counts, np.array([2, 2, 2]))

    def test_a_layer_slice_takes_a_python_slice_too(self):
        """``isel(layer=slice(...))`` is the natural spelling for a contiguous range."""
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(N_TIME, N_STATION, 3),
            _data=np.zeros((N_TIME, N_STATION, 3)),
        )
        dataset = _dataset(
            cross_sections=None,
            variables={"salinity": variable},
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0, -3.0]),
        )
        assert dataset.isel(layer=slice(0, 2)).n_layer == 2

    def test_axis_for_reads_the_shared_axis_on_an_orthogonal_dataset(self):
        """Every location sees the same axis, so no offsets are involved."""
        dataset = _dataset()
        np.testing.assert_array_equal(dataset.axis_for("gauge_c"), dataset.axis)

    def test_axis_for_reads_one_row_on_an_incomplete_dataset(self):
        """Per-location times, so gauge j gets row j -- not the whole 2-D block."""
        axis = SeriesAxis(
            values=np.array(
                [
                    [0.0, 1.0, 2.0, 3.0, 4.0],
                    [10.0, 11.0, 12.0, 13.0, 14.0],
                    [20.0, 21.0, 22.0, 23.0, 24.0],
                ]
            ),
            name="time",
        )
        dataset = _dataset(
            cross_sections=None, variables={"waterlevel": _waterlevel()}, axis=axis
        )
        np.testing.assert_array_equal(
            dataset.axis_for("gauge_b"), np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        )

    def test_a_metadata_only_variable_tracks_the_selection(self):
        """A variable with no values still has its SHAPE follow the subset.

        There is no array to measure, so the shape has to be computed. Carrying the declared shape
        through unchanged made the subset violate its own axis invariant: slicing to two steps left
        the variable claiming five, and the constructor refused a dataset that was consistent --
        "has 5 steps but the 'time' axis has 2".
        """
        variable = SamplingVariable(
            name="waterlevel", location="station", shape=(N_TIME, N_STATION)
        )
        dataset = _dataset(cross_sections=None, variables={"waterlevel": variable})
        picked = dataset.isel(axis=slice(0, 2))
        assert picked["waterlevel"].shape == (2, N_STATION), picked["waterlevel"].shape
        assert picked["waterlevel"].data is None, (
            "a metadata-only variable gained values"
        )

    def test_a_metadata_only_variable_tracks_a_location_selection(self):
        """The same for the location extent, which is the other half of the shape."""
        variable = SamplingVariable(
            name="waterlevel", location="station", shape=(N_TIME, N_STATION)
        )
        dataset = _dataset(cross_sections=None, variables={"waterlevel": variable})
        picked = dataset.sel(names=["gauge_a"])
        assert picked["waterlevel"].shape == (N_TIME, 1), picked["waterlevel"].shape


class TestTheActiveMaskFollowsSelection:
    """A validity mask must move exactly as its data moves, or it blanks the wrong elements."""

    @staticmethod
    def _masked() -> SamplingDataset:
        """A variable whose mask is False only at step 0 of gauge 0 -- asymmetric on purpose."""
        data = np.array(
            [
                [100.0 * station + step for station in range(N_STATION)]
                for step in range(N_TIME)
            ]
        )
        active = np.ones((N_TIME, N_STATION), dtype=bool)
        active[0, 0] = False
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(N_TIME, N_STATION),
            _data=data,
            active=active,
        )
        return _dataset(cross_sections=None, variables={"waterlevel": variable})

    def test_an_axis_selection_slices_the_mask(self):
        """Slicing the values without the mask would leave them different lengths."""
        picked = self._masked().isel(axis=slice(0, 2))
        mask = picked["waterlevel"].active
        assert mask.shape == (2, N_STATION), mask.shape
        assert not mask[0, 0], "the masked element moved"

    def test_a_location_selection_slices_the_mask(self):
        """Picking gauge 0 must carry its False, not gauge 1's True."""
        picked = self._masked().sel(names=["gauge_a"])
        mask = picked["waterlevel"].active
        assert mask.shape == (N_TIME, 1), mask.shape
        assert not mask[0, 0], "the mask did not follow the selected gauge"

    def test_the_mask_and_the_data_stay_the_same_shape(self):
        """This is the invariant the constructor checks, so a selection must preserve it."""
        picked = self._masked().isel(axis=[0, 2]).sel(names=["gauge_a", "gauge_b"])
        variable = picked["waterlevel"]
        assert variable.active.shape == np.asarray(variable.data).shape, (
            f"mask {variable.active.shape} vs data {np.asarray(variable.data).shape}"
        )
