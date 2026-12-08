"""CF chapter 9 ``timeSeries`` read/write for a SamplingDataset (issue #1758).

Implemented to the **specification**, not to any one producer's files. No CF ``timeSeries`` file
written by other software is available here, so these tests prove the writer and reader agree with
each other and that the on-disk result carries what CF requires (``featureType``, a
``cf_role="timeseries_id"`` instance variable, the right dimensions per layout). They cannot prove
the reader handles third-party output -- that gap is tracked separately.

All four CF layouts round-trip. The two ragged forms differ only in how an observation is tied to
its station: contiguous by per-station row counts, indexed by a per-observation station index.
"""

import warnings

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal
from shapely.geometry import LineString, Point

from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
from pyramids.netcdf.cf import write_attributes_to_md_array
from pyramids.netcdf.sampling_io import (
    read_cf_timeseries,
    sniff_timeseries_layout,
    write_cf_timeseries,
)

N_TIME = 4
N_STATION = 3


def _stations() -> FeatureCollection:
    """Three named gauges at distinct coordinates."""
    collection = FeatureCollection.from_xyz(
        [3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326
    )
    collection["name"] = ["gauge_a", "gauge_b", "gauge_c"]
    return collection


def _orthogonal() -> SamplingDataset:
    """A shared-axis dataset; column j holds 100*j + step so a transpose is visible."""
    data = np.array(
        [
            [100.0 * station + step for station in range(N_STATION)]
            for step in range(N_TIME)
        ]
    )
    variable = SamplingVariable(
        name="waterlevel",
        location="station",
        shape=(N_TIME, N_STATION),
        units="m",
        standard_name="sea_surface_height",
        _data=data,
    )
    return SamplingDataset(
        stations=_stations(),
        cross_sections=None,
        variables={"waterlevel": variable},
        axis=SeriesAxis(values=np.arange(float(N_TIME)), name="time"),
        crs_wkt=_stations().crs.to_wkt(),
    )


def _ragged() -> SamplingDataset:
    """A ragged dataset with uneven runs, 2 / 5 / 3."""
    counts = np.array([2, 5, 3])
    total = int(counts.sum())
    data = np.concatenate([100.0 * g + np.arange(c) for g, c in enumerate(counts)])
    variable = SamplingVariable(
        name="waterlevel", location="station", shape=(total,), units="m", _data=data
    )
    return SamplingDataset(
        stations=_stations(),
        cross_sections=None,
        variables={"waterlevel": variable},
        axis=SeriesAxis(values=np.arange(float(total)), name="time", counts=counts),
        crs_wkt=_stations().crs.to_wkt(),
    )


def _incomplete() -> SamplingDataset:
    """Per-station times of equal length -- CF's incomplete multidimensional layout."""
    axis = SeriesAxis(
        values=np.tile(np.arange(float(N_TIME)), (N_STATION, 1)), name="time"
    )
    data = np.array(
        [
            [100.0 * station + step for station in range(N_STATION)]
            for step in range(N_TIME)
        ]
    )
    variable = SamplingVariable(
        name="waterlevel",
        location="station",
        shape=(N_TIME, N_STATION),
        units="m",
        _data=data,
    )
    return SamplingDataset(
        stations=_stations(),
        cross_sections=None,
        variables={"waterlevel": variable},
        axis=axis,
        crs_wkt=_stations().crs.to_wkt(),
    )


class TestWhatCfRequiresIsOnDisk:
    """The spec's own markers, checked by reopening the file rather than trusting the writer."""

    def test_the_global_feature_type_is_written(self, tmp_path):
        """A reader keys on ``featureType`` first; without it the file is not a DSG at all."""
        path = str(tmp_path / "orth.nc")
        write_cf_timeseries(_orthogonal(), path)
        dataset = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        attribute = dataset.GetRootGroup().GetAttribute("featureType")
        assert attribute is not None, "featureType is absent"
        assert attribute.ReadAsString() == "timeSeries", attribute.ReadAsString()

    def test_an_instance_variable_carries_the_timeseries_id_role(self, tmp_path):
        """CF requires at least one instance variable with ``cf_role = "timeseries_id"``."""
        path = str(tmp_path / "orth.nc")
        write_cf_timeseries(_orthogonal(), path)
        dataset = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        group = dataset.GetRootGroup()
        # GetAttribute RAISES for a missing attribute rather than returning None, so the lookup
        # has to go through GetAttributes() first.
        roles = {}
        for name in group.GetMDArrayNames():
            array = group.OpenMDArray(name)
            present = {attribute.GetName() for attribute in array.GetAttributes()}
            if "cf_role" in present:
                roles[name] = array.GetAttribute("cf_role").ReadAsString()
        assert "timeseries_id" in roles.values(), (
            f"no cf_role=timeseries_id among {roles}"
        )

    def test_the_station_coordinates_are_written_with_standard_names(self, tmp_path):
        """Without ``standard_name`` a consumer cannot tell lon from lat."""
        path = str(tmp_path / "orth.nc")
        write_cf_timeseries(_orthogonal(), path)
        dataset = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        group = dataset.GetRootGroup()
        names = set(group.GetMDArrayNames())
        assert {"lon", "lat"} <= names, names
        assert (
            group.OpenMDArray("lon").GetAttribute("standard_name").ReadAsString()
            == "longitude"
        )


class TestTheLayoutSnifferReadsTheFile:
    """Which layout a file is in is read off the file, not guessed or passed in."""

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            (_orthogonal, "orthogonal"),
            (_incomplete, "incomplete"),
            (_ragged, "contiguous_ragged"),
        ],
    )
    def test_each_written_layout_is_sniffed_back(self, tmp_path, build, expected):
        """The writer picks a layout from the in-memory axis; the sniffer must agree."""
        path = str(tmp_path / f"{expected}.nc")
        write_cf_timeseries(build(), path)
        assert sniff_timeseries_layout(path) == expected, sniff_timeseries_layout(path)

    def test_the_indexed_ragged_layout_is_sniffed(self, tmp_path):
        """Indexed ragged ties each observation to a station by index, not by row counts."""
        path = str(tmp_path / "indexed.nc")
        write_cf_timeseries(_ragged(), path, ragged_form="indexed")
        assert sniff_timeseries_layout(path) == "indexed_ragged"

    def test_a_file_that_is_not_a_timeseries_is_refused(self, tmp_path):
        """A plain NetCDF has no ``featureType``, so reading it as one would invent structure."""
        path = str(tmp_path / "plain.nc")
        handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
        group = handle.GetRootGroup()
        dimension = group.CreateDimension("x", None, None, 2)
        array = group.CreateMDArray(
            "v", [dimension], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        )
        # Values must actually be written, or the file is never materialised and the refusal comes
        # from "not a supported format" rather than from the missing featureType -- which would be
        # the test passing for the wrong reason.
        array.Write(np.zeros(2))
        handle.FlushCache()
        # EVERY reference must go, not just the dataset handle: `group`/`dimension`/`array` keep
        # the dataset alive, so the file stays unflushed and reopening it fails as "not a
        # supported format" -- which would make this test pass for the wrong reason.
        array, dimension, group, handle = None, None, None, None
        with pytest.raises(ValueError, match="(?i)featuretype"):
            sniff_timeseries_layout(path)


class TestRoundTrip:
    """A file written here reads back equal. All four layouts."""

    def test_orthogonal_round_trips(self, tmp_path):
        """Shared axis, rectangular values, the common case."""
        path = str(tmp_path / "orth.nc")
        original = _orthogonal()
        write_cf_timeseries(original, path)
        back = read_cf_timeseries(path)
        assert back.station_names == original.station_names, back.station_names
        assert back.axis_layout == "orthogonal", back.axis_layout
        np.testing.assert_allclose(back.axis, original.axis)
        np.testing.assert_allclose(back["waterlevel"].data, original["waterlevel"].data)

    def test_the_values_are_not_transposed(self, tmp_path):
        """CF writes ``(station, time)`` and this model holds ``(time, station)``.

        The fixture puts ``100 * j + step`` in column ``j``, so a missing transpose on either side
        shows up as values from the wrong gauge rather than as a shape error -- which is why this
        is asserted per element and not just on ``.shape``.
        """
        path = str(tmp_path / "orth.nc")
        write_cf_timeseries(_orthogonal(), path)
        back = read_cf_timeseries(path)
        np.testing.assert_allclose(back["waterlevel"].data[0], [0.0, 100.0, 200.0])
        np.testing.assert_allclose(
            back["waterlevel"].data[:, 1], [100.0, 101.0, 102.0, 103.0]
        )

    def test_incomplete_round_trips(self, tmp_path):
        """Per-station times, equal length."""
        path = str(tmp_path / "inc.nc")
        original = _incomplete()
        write_cf_timeseries(original, path)
        back = read_cf_timeseries(path)
        assert back.axis_layout == "incomplete", back.axis_layout
        np.testing.assert_allclose(
            np.asarray(back.series_axis.values), np.asarray(original.series_axis.values)
        )

    def test_contiguous_ragged_round_trips(self, tmp_path):
        """Uneven runs, tied to stations by per-station row counts."""
        path = str(tmp_path / "cr.nc")
        original = _ragged()
        write_cf_timeseries(original, path)
        back = read_cf_timeseries(path)
        assert back.axis_layout == "ragged", back.axis_layout
        np.testing.assert_array_equal(
            back.series_axis.counts, original.series_axis.counts
        )
        np.testing.assert_allclose(
            back.series_for("gauge_b", "waterlevel"),
            original.series_for("gauge_b", "waterlevel"),
        )

    def test_indexed_ragged_round_trips(self, tmp_path):
        """The other ragged form; it must land in the same in-memory shape."""
        path = str(tmp_path / "ir.nc")
        original = _ragged()
        write_cf_timeseries(original, path, ragged_form="indexed")
        back = read_cf_timeseries(path)
        assert back.axis_layout == "ragged", back.axis_layout
        np.testing.assert_array_equal(
            back.series_axis.counts, original.series_axis.counts
        )
        np.testing.assert_allclose(
            back.series_for("gauge_c", "waterlevel"),
            original.series_for("gauge_c", "waterlevel"),
        )

    def test_both_ragged_forms_read_to_the_same_dataset(self, tmp_path):
        """They are two encodings of one thing, so the in-memory result must not differ."""
        contiguous = str(tmp_path / "c.nc")
        indexed = str(tmp_path / "i.nc")
        write_cf_timeseries(_ragged(), contiguous)
        write_cf_timeseries(_ragged(), indexed, ragged_form="indexed")
        first = read_cf_timeseries(contiguous)
        second = read_cf_timeseries(indexed)
        np.testing.assert_array_equal(
            first.series_axis.counts, second.series_axis.counts
        )
        np.testing.assert_allclose(first["waterlevel"].data, second["waterlevel"].data)

    def test_units_and_standard_name_survive(self, tmp_path):
        """A value without units is not a measurement, so they are part of the round trip."""
        path = str(tmp_path / "orth.nc")
        write_cf_timeseries(_orthogonal(), path)
        back = read_cf_timeseries(path)
        assert back["waterlevel"].units == "m", back["waterlevel"].units
        assert back["waterlevel"].standard_name == "sea_surface_height"

    def test_the_coordinates_survive(self, tmp_path):
        """Station positions are the point of a geospatial type."""
        path = str(tmp_path / "orth.nc")
        original = _orthogonal()
        write_cf_timeseries(original, path)
        back = read_cf_timeseries(path)
        np.testing.assert_allclose(
            np.asarray(back.stations.geometry.x),
            np.asarray(original.stations.geometry.x),
        )
        assert back.epsg == 4326, back.epsg

    def test_a_cross_section_only_dataset_is_refused_by_the_writer(self, tmp_path):
        """CF ``timeSeries`` describes point stations; a polyline has no place in it.

        Writing the section's vertices as a station would claim a measurement at a point that was
        never measured, so the writer refuses rather than silently degrading the geometry.
        """
        import geopandas as gpd
        from shapely.geometry import LineString

        sections = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["weir"]}, geometry=[LineString([(0, 0), (0, 1)])], crs=4326
            )
        )
        variable = SamplingVariable(
            name="discharge",
            location="cross_section",
            shape=(N_TIME, 1),
            _data=np.zeros((N_TIME, 1)),
        )
        dataset = SamplingDataset(
            stations=None,
            cross_sections=sections,
            variables={"discharge": variable},
            axis=SeriesAxis(values=np.arange(float(N_TIME))),
        )
        # Matches the WRITER's own wording, not just "point". A looser regex also matched the
        # defensive guard inside _write_instances, so mutating the writer's refusal away left this
        # test green -- it could not tell the two refusals apart.
        with pytest.raises(ValueError, match="never measured"):
            write_cf_timeseries(dataset, str(tmp_path / "sections.nc"))


class TestAStationWithNoObservations:
    """A gauge that recorded nothing in the window is normal CF, not an error (#1758).

    This is what makes ``minlength`` load-bearing when decoding the indexed-ragged form. With
    every station having at least one observation, ``np.bincount`` returns the right length by
    accident, and dropping ``minlength`` passed all 17 other tests.
    """

    @staticmethod
    def _with_empty_station() -> SamplingDataset:
        """Three gauges where the middle one has no observations: counts 2 / 0 / 3."""
        counts = np.array([2, 0, 3])
        total = int(counts.sum())
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(total,),
            units="m",
            _data=np.arange(float(total)),
        )
        return SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"waterlevel": variable},
            axis=SeriesAxis(values=np.arange(float(total)), name="time", counts=counts),
            crs_wkt=_stations().crs.to_wkt(),
        )

    def test_contiguous_ragged_keeps_the_empty_station(self, tmp_path):
        """Its row count is 0, which the file states explicitly."""
        path = str(tmp_path / "empty_c.nc")
        write_cf_timeseries(self._with_empty_station(), path)
        back = read_cf_timeseries(path)
        np.testing.assert_array_equal(back.series_axis.counts, np.array([2, 0, 3]))
        assert back.n_station == 3, back.n_station

    def test_indexed_ragged_keeps_the_empty_station(self, tmp_path):
        """No observation carries its index, so the count must come from the station dimension.

        Decoding by ``np.bincount`` alone returns a 2-long array here and the station silently
        disappears; ``minlength=n_station`` is what keeps it.
        """
        path = str(tmp_path / "empty_i.nc")
        write_cf_timeseries(self._with_empty_station(), path, ragged_form="indexed")
        back = read_cf_timeseries(path)
        np.testing.assert_array_equal(back.series_axis.counts, np.array([2, 0, 3]))
        assert back.series_for("gauge_b", "waterlevel").size == 0

    def test_the_other_stations_runs_are_still_correct(self, tmp_path):
        """An empty run in the middle is where the offsets most easily slip."""
        path = str(tmp_path / "empty_i2.nc")
        write_cf_timeseries(self._with_empty_station(), path, ragged_form="indexed")
        back = read_cf_timeseries(path)
        np.testing.assert_allclose(back.series_for("gauge_a", "waterlevel"), [0.0, 1.0])
        np.testing.assert_allclose(
            back.series_for("gauge_c", "waterlevel"), [2.0, 3.0, 4.0]
        )

    @staticmethod
    def _with_empty_last_station() -> SamplingDataset:
        """Counts 2 / 3 / 0 -- the LAST gauge recorded nothing."""
        counts = np.array([2, 3, 0])
        total = int(counts.sum())
        variable = SamplingVariable(
            name="waterlevel",
            location="station",
            shape=(total,),
            units="m",
            _data=np.arange(float(total)),
        )
        return SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"waterlevel": variable},
            axis=SeriesAxis(values=np.arange(float(total)), name="time", counts=counts),
            crs_wkt=_stations().crs.to_wkt(),
        )

    def test_an_empty_LAST_station_survives_the_indexed_form(self, tmp_path):
        """Position matters, and the middle case does not test what it looks like it tests.

        ``np.bincount`` returns ``max(index) + 1`` entries. With the empty gauge in the *middle*
        the highest index is still the last station's, so the length comes out right by accident
        and dropping ``minlength`` passed all 20 other tests. Only an empty **trailing** station
        shortens the result and makes the station vanish -- which this pins.
        """
        path = str(tmp_path / "empty_last.nc")
        write_cf_timeseries(
            self._with_empty_last_station(), path, ragged_form="indexed"
        )
        back = read_cf_timeseries(path)
        np.testing.assert_array_equal(back.series_axis.counts, np.array([2, 3, 0]))
        assert back.n_station == 3, back.n_station
        assert back.series_for("gauge_c", "waterlevel").size == 0


class TestTheCrsActuallySurvives:
    """A non-4326 CRS, because 4326 cannot distinguish a round trip from the fallback.

    This exists because of a real bug. ``_read_stations`` falls back to ``crs=... or 4326``, and the
    CRS read was guarded by ``"crs" in group.GetMDArrayNames()`` -- which is **always false** for a
    scalar array, since GDAL does not list a dimensionless array there. So the CRS was silently
    dropped and every dataset read back as 4326. The original round-trip test passed because its
    fixture was 4326, making the bug invisible. Found by chasing an uncovered line, not by the
    tests.
    """

    @staticmethod
    def _projected() -> SamplingDataset:
        """Two gauges in EPSG:3857, with coordinates far outside degree range."""
        gauges = FeatureCollection.from_xyz(
            [300000.0, 400000.0], [5600000.0, 5700000.0], crs=3857
        )
        gauges["name"] = ["a", "b"]
        variable = SamplingVariable(
            name="level",
            location="station",
            shape=(3, 2),
            units="m",
            _data=np.zeros((3, 2)),
        )
        return SamplingDataset(
            stations=gauges,
            cross_sections=None,
            variables={"level": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=gauges.crs.to_wkt(),
        )

    def test_a_projected_crs_round_trips(self, tmp_path):
        """EPSG:3857 in, EPSG:3857 out -- not the 4326 fallback."""
        path = str(tmp_path / "proj.nc")
        write_cf_timeseries(self._projected(), path)
        assert read_cf_timeseries(path).epsg == 3857, read_cf_timeseries(path).epsg

    def test_the_projected_coordinates_round_trip(self, tmp_path):
        """Reading 3857 metres as 4326 degrees would not error -- only the values would be absurd."""
        path = str(tmp_path / "proj2.nc")
        write_cf_timeseries(self._projected(), path)
        back = read_cf_timeseries(path)
        np.testing.assert_allclose(
            np.asarray(back.stations.geometry.x), [300000.0, 400000.0]
        )

    def test_a_dataset_with_no_crs_reads_back_without_one(self, tmp_path):
        """Absent is a valid state and must not be invented."""
        gauges = FeatureCollection.from_xyz([0.0, 1.0], [0.0, 1.0], crs=None)
        gauges["name"] = ["a", "b"]
        variable = SamplingVariable(
            name="level", location="station", shape=(3, 2), _data=np.zeros((3, 2))
        )
        dataset = SamplingDataset(
            stations=gauges,
            cross_sections=None,
            variables={"level": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
        )
        path = str(tmp_path / "nocrs.nc")
        write_cf_timeseries(dataset, path)
        assert read_cf_timeseries(path) is not None


class TestWriterRefusalsAndPassThrough:
    """The remaining writer paths: bad arguments, global attributes, and mixed-kind datasets."""

    def test_an_unknown_ragged_form_is_refused(self, tmp_path):
        """A typo must not silently fall through to the contiguous default."""
        dataset = _orthogonal()
        path = str(tmp_path / "x.nc")
        with pytest.raises(ValueError, match="(?i)ragged_form"):
            write_cf_timeseries(dataset, path, ragged_form="nonsense")

    def test_string_global_attributes_are_written(self, tmp_path):
        """File-level provenance is part of what a reader expects to find."""
        dataset = SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"waterlevel": _orthogonal()["waterlevel"]},
            axis=SeriesAxis(values=np.arange(float(N_TIME)), name="time"),
            global_attributes={"title": "gauge network", "source": "unit test"},
            crs_wkt=_stations().crs.to_wkt(),
        )
        path = str(tmp_path / "attrs.nc")
        write_cf_timeseries(dataset, path)
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        present = {
            a.GetName(): a.ReadAsString() for a in handle.GetRootGroup().GetAttributes()
        }
        assert present.get("title") == "gauge network", present

    def test_a_non_string_global_attribute_is_skipped_not_fatal(self, tmp_path):
        """GDAL's attribute writing is type-limited, so a number must not abort the write."""
        dataset = SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"waterlevel": _orthogonal()["waterlevel"]},
            axis=SeriesAxis(values=np.arange(float(N_TIME)), name="time"),
            global_attributes={"version": 3},
            crs_wkt=_stations().crs.to_wkt(),
        )
        write_cf_timeseries(dataset, str(tmp_path / "numattr.nc"))

    def test_cross_section_variables_are_skipped_when_stations_are_present(
        self, tmp_path
    ):
        """CF timeSeries has no place for an integrated flux, so only station variables go out.

        The dataset is legal and carries both kinds; the writer must drop the section variable
        rather than refuse the whole file or write it as if it were a station series.
        """
        import geopandas as gpd
        from shapely.geometry import LineString

        sections = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["weir"]}, geometry=[LineString([(3, 51), (3, 52)])], crs=4326
            )
        )
        dataset = SamplingDataset(
            stations=_stations(),
            cross_sections=sections,
            variables={
                "waterlevel": _orthogonal()["waterlevel"],
                "discharge": SamplingVariable(
                    name="discharge",
                    location="cross_section",
                    shape=(N_TIME, 1),
                    _data=np.zeros((N_TIME, 1)),
                ),
            },
            axis=SeriesAxis(values=np.arange(float(N_TIME)), name="time"),
            crs_wkt=_stations().crs.to_wkt(),
        )
        path = str(tmp_path / "mixed.nc")
        # The drop is deliberate, but it is no longer silent: the writer warns and names what it
        # left out (review round 1, M6). Asserting the warning here keeps this test honest about
        # the whole contract rather than only its data half -- and stops the warning leaking into
        # every other test's output.
        with pytest.warns(UserWarning, match="discharge"):
            write_cf_timeseries(dataset, path)
        back = read_cf_timeseries(path)
        assert "waterlevel" in back, back.variable_names
        assert "discharge" not in back, back.variable_names

    def test_a_variable_without_units_writes_and_reads(self, tmp_path):
        """units is optional, so its absence must not break the SetUnit path."""
        variable = SamplingVariable(
            name="count",
            location="station",
            shape=(N_TIME, N_STATION),
            _data=np.zeros((N_TIME, N_STATION)),
        )
        dataset = SamplingDataset(
            stations=_stations(),
            cross_sections=None,
            variables={"count": variable},
            axis=SeriesAxis(values=np.arange(float(N_TIME)), name="time"),
            crs_wkt=_stations().crs.to_wkt(),
        )
        path = str(tmp_path / "nounits.nc")
        write_cf_timeseries(dataset, path)
        assert read_cf_timeseries(path)["count"].units is None


class TestReaderRefusals:
    """The sniffer's two refusals, which guard against reading structure that is not there."""

    def test_a_file_that_is_not_netcdf_at_all_is_refused_as_a_value_error(
        self, tmp_path
    ):
        """GDAL raises RuntimeError from deep inside; this module owes a ValueError naming the path.

        Without the conversion the caller sees a GDAL internal error instead of a refusal they can
        act on.
        """
        path = tmp_path / "not_netcdf.txt"
        path.write_text("this is plainly not a NetCDF file", encoding="utf-8")
        with pytest.raises(ValueError, match="(?i)multidimensional"):
            sniff_timeseries_layout(str(path))

    def test_a_timeseries_file_with_no_time_variable_is_refused(self, tmp_path):
        """featureType alone is not enough -- the axis has to be identifiable."""
        path = str(tmp_path / "no_time.nc")
        handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
        group = handle.GetRootGroup()
        group.CreateAttribute(
            "featureType", [], gdal.ExtendedDataType.CreateString()
        ).WriteString("timeSeries")
        dimension = group.CreateDimension("station", None, None, 2)
        array = group.CreateMDArray(
            "lon", [dimension], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        )
        array.Write(np.zeros(2))
        handle.FlushCache()
        array, dimension, group, handle = None, None, None, None
        with pytest.raises(ValueError, match="standard_name='time'"):
            sniff_timeseries_layout(path)


class TestCoordinateVariablesFollowTheCRS:
    """Review round 1, M3 + M4: the coordinate labels and units written to the file.

    Both defects were invisible to a pyramids-to-pyramids round trip, because the scalar `crs`
    array carries the WKT and the reader uses it. These tests read the ARRAYS a third-party CF
    reader would read, which is where the file was wrong.
    """

    @staticmethod
    def _dataset(crs: int, xs: list[float], ys: list[float]) -> SamplingDataset:
        """Three stations in ``crs`` at the given coordinates."""
        stations = FeatureCollection.from_xyz(xs, ys, crs=crs)
        stations["name"] = ["a", "b", "c"]
        variable = SamplingVariable(
            name="wl",
            location="station",
            shape=(4, 3),
            units="m",
            _data=np.zeros((4, 3)),
        )
        return SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={"wl": variable},
            axis=SeriesAxis(values=np.arange(4.0)),
            crs_wkt=stations.crs.to_wkt(),
        )

    @staticmethod
    def _coordinate_arrays(path: str) -> dict[str, tuple[dict[str, str], str]]:
        """Each horizontal coordinate array's attributes and GDAL unit, read off the file."""
        handle = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
        root = handle.GetRootGroup()
        found = {}
        for name in root.GetMDArrayNames():
            if name in {"lon", "lat", "x", "y"}:
                array = root.OpenMDArray(name)
                found[name] = (
                    {
                        attribute.GetName(): attribute.ReadAsString()
                        for attribute in array.GetAttributes()
                    },
                    array.GetUnit(),
                )
        root = None
        handle = None
        return found

    def test_a_geographic_dataset_writes_lon_lat_in_degrees(self, tmp_path):
        """The common case keeps its spelling, and now carries units."""
        path = tmp_path / "geo.nc"
        write_cf_timeseries(
            self._dataset(4326, [3.0, 4.0, 5.0], [51.0, 52.0, 53.0]), str(path)
        )
        arrays = self._coordinate_arrays(str(path))
        assert set(arrays) == {"lon", "lat"}, sorted(arrays)
        assert arrays["lon"][0]["standard_name"] == "longitude"
        assert arrays["lon"][1] == "degrees_east", (
            f"units missing: {arrays['lon'][1]!r}"
        )
        assert arrays["lat"][1] == "degrees_north", (
            f"units missing: {arrays['lat'][1]!r}"
        )

    def test_a_projected_dataset_does_not_call_metres_longitude(self, tmp_path):
        """Measured before the fix: metres (3.3e5) labelled ``standard_name = longitude``.

        Any CF reader would have placed these stations outside the valid longitude range.
        """
        path = tmp_path / "proj.nc"
        write_cf_timeseries(
            self._dataset(
                3857, [333958.0, 445277.0, 556597.0], [6629518.0, 6800125.0, 6982997.0]
            ),
            str(path),
        )
        arrays = self._coordinate_arrays(str(path))
        assert set(arrays) == {"x", "y"}, (
            f"projected coordinates named {sorted(arrays)}"
        )
        assert arrays["x"][0]["standard_name"] == "projection_x_coordinate"
        assert arrays["y"][0]["standard_name"] == "projection_y_coordinate"
        assert arrays["x"][1] == "m", f"expected metres, got {arrays['x'][1]!r}"
        for attrs, _ in arrays.values():
            assert "longitude" not in attrs.get("standard_name", "")
            assert "latitude" not in attrs.get("standard_name", "")

    def test_a_projected_file_still_round_trips_through_the_reader(self, tmp_path):
        """Renaming the arrays must not cost the capability -- the reader accepts both."""
        path = tmp_path / "proj.nc"
        write_cf_timeseries(
            self._dataset(
                3857, [333958.0, 445277.0, 556597.0], [6629518.0, 6800125.0, 6982997.0]
            ),
            str(path),
        )
        back = read_cf_timeseries(str(path))
        assert back.epsg == 3857, back.epsg
        np.testing.assert_allclose(back.stations.geometry.x[0], 333958.0)
        assert back.station_names == ["a", "b", "c"], back.station_names

    def test_a_file_declaring_timeSeries_without_coordinates_is_refused_by_name(
        self, tmp_path
    ):
        """The reader looks for two spellings now, so "not found" must name both.

        The file has to DECLARE ``featureType = timeSeries`` to reach this check -- without it the
        featureType gate refuses it first, which is a different and correct refusal. That gate
        firing first is why this error needs a file built by hand rather than one merely missing
        its coordinates.
        """
        path = tmp_path / "declared.nc"
        handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
        root = handle.GetRootGroup()
        write_attributes_to_md_array(root, {"featureType": "timeSeries"})
        station = root.CreateDimension("station", None, None, 2)
        names = root.CreateMDArray(
            "station_name", [station], gdal.ExtendedDataType.CreateString()
        )
        write_attributes_to_md_array(names, {"cf_role": "timeseries_id"})
        names.Write(["a", "b"])
        # A time variable too: the featureType gate and the axis-identification check both fire
        # before the coordinate lookup, so a file missing ONLY its coordinates is the only one
        # that reaches it -- which is also the only shape a real malformed file would have.
        time_dim = root.CreateDimension("time", None, None, 2)
        clock = root.CreateMDArray(
            "time", [time_dim], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        )
        write_attributes_to_md_array(clock, {"standard_name": "time"})
        clock.Write(np.arange(2.0))
        clock = None
        time_dim = None
        names = None
        station = None
        root = None
        handle = None
        with pytest.raises(ValueError, match=r"\['lon', 'x'\]"):
            read_cf_timeseries(str(path))


class TestTheWriterStatesItsLimits:
    """Review round 1, M6 + M7: two limits that were real but unstated.

    Neither is a behaviour change to what gets written. M6's drop is deliberate and already
    tested; M7's encoding was never implemented. What was missing was saying so -- M6 lost half a
    mixed file in silence, and M7 surfaced a raw GDAL ``RuntimeError`` from a public function.
    """

    @staticmethod
    def _stations(n: int = 3) -> FeatureCollection:
        """``n`` named point stations."""
        collection = FeatureCollection.from_xyz(
            [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
        )
        collection["name"] = [f"s{i}" for i in range(n)]
        return collection

    @staticmethod
    def _sections() -> FeatureCollection:
        """Two named polyline cross-sections."""
        frame = gpd.GeoDataFrame(
            {"name": ["c0", "c1"]},
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(2, 2), (3, 3)])],
            crs=4326,
        )
        return FeatureCollection(frame)

    def test_a_three_dimensional_dataset_is_refused_by_name(self, tmp_path):
        """Measured before the fix: ``RuntimeError: Illegal numpy array rank 3`` from GDAL.

        The message now names the vertical dimension, the CF featureType that would encode it,
        and a way forward.
        """
        variable = SamplingVariable(
            name="sal", location="station", shape=(3, 3, 2), _data=np.zeros((3, 3, 2))
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="timeSeriesProfile"):
            write_cf_timeseries(dataset, str(tmp_path / "deep.nc"))

    def test_the_refusal_names_the_offending_variable(self, tmp_path):
        """A caller with twenty variables needs to know which one is 3-D."""
        variable = SamplingVariable(
            name="salinity",
            location="station",
            shape=(3, 3, 2),
            _data=np.zeros((3, 3, 2)),
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={"salinity": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="salinity"):
            write_cf_timeseries(dataset, str(tmp_path / "deep.nc"))

    def test_a_ragged_depth_dataset_is_refused_too(self, tmp_path):
        """The other vertical mode reaches the same wall, with its OWN message.

        Round 2 (R2-M3) split these: ragged depth has no single level to select, so prescribing
        `isel(layer=[0])` at it was advice that could not be followed. The message now says what
        to do instead.
        """
        layers = RaggedLayers(values=-np.arange(1.0, 7.0), counts=np.array([1, 2, 3]))
        variable = SamplingVariable(
            name="sal", location="station", shape=(3, 6), _data=np.zeros((3, 6))
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={"sal": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            ragged_layers=layers,
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="ragged depth"):
            write_cf_timeseries(dataset, str(tmp_path / "ragged.nc"))

    def test_a_two_dimensional_dataset_is_not_refused(self, tmp_path):
        """The guard must not catch the shape the writer exists for."""
        variable = SamplingVariable(
            name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={"wl": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        path = write_cf_timeseries(dataset, str(tmp_path / "flat.nc"))
        assert read_cf_timeseries(path).station_names == ["s0", "s1", "s2"]

    def test_writing_a_mixed_dataset_warns_and_names_what_it_drops(self, tmp_path):
        """The drop stays; the silence does not.

        A model history file routinely carries both kinds, so this is the common path, and it
        was losing the cross-section half with no warning, log or return value to say so.
        """
        level = SamplingVariable(
            name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
        )
        flux = SamplingVariable(
            name="discharge",
            location="cross_section",
            shape=(3, 2),
            _data=np.zeros((3, 2)),
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=self._sections(),
            variables={"wl": level, "discharge": flux},
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with pytest.warns(UserWarning, match="discharge"):
            path = write_cf_timeseries(dataset, str(tmp_path / "mixed.nc"))
        back = read_cf_timeseries(path)
        assert list(back.variables) == ["wl"], list(back.variables)
        assert back.n_section == 0, back.n_section

    def test_a_station_only_dataset_does_not_warn(self, tmp_path):
        """The warning must fire on the lossy path only, or it becomes noise to filter out."""
        level = SamplingVariable(
            name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={"wl": level},
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            write_cf_timeseries(dataset, str(tmp_path / "clean.nc"))


class TestWriterAndReaderEdges:
    """Branches the round-1 fixes added or left, reached deliberately."""

    @staticmethod
    def _crs_less() -> FeatureCollection:
        """Three named stations with NO declared CRS.

        `crs_wkt=None` alone is not enough: the constructor derives the dataset's WKT from its
        location group, so a 4326 group yields a 4326 dataset however the parameter is passed.
        """
        frame = gpd.GeoDataFrame(
            {"name": ["s0", "s1", "s2"]},
            geometry=[Point(float(i), 50.0 + i) for i in range(3)],
            crs=None,
        )
        return FeatureCollection(frame)

    @staticmethod
    def _stations(n: int = 3) -> FeatureCollection:
        """``n`` named point stations in EPSG:4326."""
        collection = FeatureCollection.from_xyz(
            [float(i) for i in range(n)], [50.0 + i for i in range(n)], crs=4326
        )
        collection["name"] = [f"s{i}" for i in range(n)]
        return collection

    def test_a_ragged_dataset_cannot_carry_a_cross_section_at_all(self):
        """Why the ragged writer's cross-section filter is unreachable rather than untested.

        A ragged axis describes a specific list of locations, so the constructor refuses one
        alongside both groups. The dataset the writer's filter would skip therefore cannot be
        built, which is recorded here so the coupling is visible from the test suite too.
        """
        sections = gpd.GeoDataFrame(
            {"name": ["c0"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
        )
        stations_arg = self._stations()
        sections_arg = FeatureCollection(sections)
        variables_arg = {
            "wl": SamplingVariable(
                name="wl", location="station", shape=(6,), _data=np.zeros(6)
            )
        }
        with pytest.raises(ValueError, match="two independent groups"):
            SamplingDataset(
                stations=stations_arg,
                cross_sections=sections_arg,
                variables=variables_arg,
                axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
            )

    def test_a_dataset_with_no_crs_writes_the_axis_role_without_units(self, tmp_path):
        """`_is_geographic(None)` is None, which must not assert degrees or metres.

        Writing `degrees_east` over coordinates with no declared CRS would claim a georeference
        the data does not have -- the same fabrication the shared CF helper refuses to make.
        """
        stations = self._crs_less()
        dataset = SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=None,
        )
        path = str(tmp_path / "nocrs.nc")
        write_cf_timeseries(dataset, path)
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        root = handle.GetRootGroup()
        array = root.OpenMDArray("lon")
        attrs = {a.GetName(): a.ReadAsString() for a in array.GetAttributes()}
        unit = array.GetUnit()
        array = None
        root = None
        handle = None
        assert attrs.get("axis") == "X", attrs
        assert "standard_name" not in attrs, f"claimed a CRS it does not have: {attrs}"
        assert unit == "", f"asserted units with no CRS: {unit!r}"

    def test_no_crs_variable_is_written_when_there_is_no_crs(self, tmp_path):
        """The scalar `crs` array is conditional, so its absence is a real state to read back."""
        stations = self._crs_less()
        dataset = SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=None,
        )
        path = str(tmp_path / "nocrsvar.nc")
        write_cf_timeseries(dataset, path)
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        names = set(handle.GetRootGroup().GetMDArrayNames())
        handle = None
        assert "crs" not in names, sorted(names)

    def test_an_unopenable_path_is_a_value_error_when_gdal_returns_none(self, tmp_path):
        """The `handle is None` guard, reached by turning GDAL's exceptions off.

        With exceptions on -- which is how pyramids configures GDAL -- `OpenEx` RAISES for a bad
        path and the guard is dead. A caller who calls `gdal.DontUseExceptions()` gets `None`
        back instead, and without this guard that becomes an `AttributeError` on `None` rather
        than a message naming the path.
        """
        missing = str(tmp_path / "absent.nc")
        gdal.DontUseExceptions()
        try:
            with pytest.raises(ValueError, match="multidimensional dataset"):
                read_cf_timeseries(missing)
        finally:
            gdal.UseExceptions()


class TestTheCoordinatesAttributePointsAtRealArrays:
    """R2-M1: the M3 rename moved the arrays and left `coordinates` naming the old pair."""

    @staticmethod
    def _dataset(crs: int, xs: list[float], ys: list[float]) -> SamplingDataset:
        """Three stations in ``crs`` carrying one 2-D station variable."""
        stations = FeatureCollection.from_xyz(xs, ys, crs=crs)
        stations["name"] = ["a", "b", "c"]
        return SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=stations.crs.to_wkt(),
        )

    @staticmethod
    def _read(path: str) -> tuple[set[str], str]:
        """The file's array names, and what its `wl` variable says its coordinates are."""
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        root = handle.GetRootGroup()
        names = set(root.GetMDArrayNames())
        array = root.OpenMDArray("wl")
        declared = {a.GetName(): a.ReadAsString() for a in array.GetAttributes()}
        array = None
        root = None
        handle = None
        return names, declared.get("coordinates", "")

    def test_a_projected_file_names_the_arrays_it_actually_holds(self, tmp_path):
        """Measured before the fix: arrays were x/y while `coordinates` said "lat lon".

        A CF reader resolving that attribute finds nothing, which is the same class of breakage
        M3 was filed for -- reintroduced by M3's own fix.
        """
        path = str(tmp_path / "proj.nc")
        write_cf_timeseries(
            self._dataset(
                3857, [333958.0, 445277.0, 556597.0], [6629518.0, 6800125.0, 6982997.0]
            ),
            path,
        )
        names, declared = self._read(path)
        referenced = set(declared.split())
        assert referenced <= names, (
            f"{declared!r} names arrays absent from {sorted(names)}"
        )
        assert "x" in referenced, declared
        assert "y" in referenced, declared

    def test_a_geographic_file_names_lon_lat(self, tmp_path):
        """The common case must keep working, with the same containment property."""
        path = str(tmp_path / "geo.nc")
        write_cf_timeseries(
            self._dataset(4326, [3.0, 4.0, 5.0], [51.0, 52.0, 53.0]), path
        )
        names, declared = self._read(path)
        referenced = set(declared.split())
        assert referenced <= names, (
            f"{declared!r} names arrays absent from {sorted(names)}"
        )
        assert "lon" in referenced, declared
        assert "lat" in referenced, declared

    def test_the_station_name_is_always_referenced(self, tmp_path):
        """The identifier belongs in `coordinates` whichever spelling the CRS picks."""
        path = str(tmp_path / "geo.nc")
        write_cf_timeseries(
            self._dataset(4326, [3.0, 4.0, 5.0], [51.0, 52.0, 53.0]), path
        )
        _, declared = self._read(path)
        assert "station_name" in declared.split(), declared


class TestTheVerticalRefusalFollowsWhatIsWritten:
    """R2-M3 + R2-M4: refuse only what would actually have been written, and advise truthfully."""

    @staticmethod
    def _stations() -> FeatureCollection:
        """Three named point stations."""
        collection = FeatureCollection.from_xyz(
            [0.0, 1.0, 2.0], [50.0, 51.0, 52.0], crs=4326
        )
        collection["name"] = ["s0", "s1", "s2"]
        return collection

    def test_a_three_dimensional_cross_section_variable_does_not_block_the_write(
        self, tmp_path
    ):
        """Measured before the fix: refused, blaming 'q' -- a variable it was going to drop.

        The sections are dropped by design, so a vertical dimension on one of them cannot make
        the station half of the file unwritable.
        """
        sections = gpd.GeoDataFrame(
            {"name": ["c0"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
        )
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=FeatureCollection(sections),
            variables={
                "wl": SamplingVariable(
                    name="wl", location="station", shape=(3, 3), _data=np.zeros((3, 3))
                ),
                "q": SamplingVariable(
                    name="q",
                    location="cross_section",
                    shape=(3, 1, 2),
                    _data=np.zeros((3, 1, 2)),
                ),
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with pytest.warns(UserWarning, match="'q'"):
            path = write_cf_timeseries(dataset, str(tmp_path / "mixed3d.nc"))
        assert read_cf_timeseries(path).station_names == ["s0", "s1", "s2"]

    def test_the_prescribed_single_level_selection_actually_writes(self, tmp_path):
        """The remedy in the refusal message must be followable -- it was not (R2-M3).

        `isel(layer=[0])` leaves a `(n_step, n_location, 1)` variable, and refusing anything with
        three dimensions refused that too, so the advice looped back to the same error.
        """
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location="station",
                    shape=(3, 3, 2),
                    _data=np.stack(
                        [np.full((3, 3), 1.0), np.full((3, 3), 9.0)], axis=2
                    ),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        path = write_cf_timeseries(dataset.isel(layer=[0]), str(tmp_path / "level0.nc"))
        back = read_cf_timeseries(path)
        np.testing.assert_allclose(back["sal"].data, np.full((3, 3), 1.0))

    def test_the_selected_level_is_the_one_written(self, tmp_path):
        """Layer 1 holds 9.0 throughout, so picking it must not silently write layer 0's 1.0."""
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location="station",
                    shape=(3, 3, 2),
                    _data=np.stack(
                        [np.full((3, 3), 1.0), np.full((3, 3), 9.0)], axis=2
                    ),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        path = write_cf_timeseries(dataset.isel(layer=[1]), str(tmp_path / "level1.nc"))
        np.testing.assert_allclose(
            read_cf_timeseries(path)["sal"].data, np.full((3, 3), 9.0)
        )

    def test_two_levels_are_still_refused(self, tmp_path):
        """Loosening the guard to a single level must not let a real profile through."""
        dataset = SamplingDataset(
            stations=self._stations(),
            cross_sections=None,
            variables={
                "sal": SamplingVariable(
                    name="sal",
                    location="station",
                    shape=(3, 3, 2),
                    _data=np.zeros((3, 3, 2)),
                )
            },
            axis=SeriesAxis(values=np.arange(3.0)),
            layer_coordinate=LayerCoordinate(values=[-1.0, -2.0]),
            crs_wkt=self._stations().crs.to_wkt(),
        )
        with pytest.raises(ValueError, match="timeSeriesProfile"):
            write_cf_timeseries(dataset, str(tmp_path / "two.nc"))
