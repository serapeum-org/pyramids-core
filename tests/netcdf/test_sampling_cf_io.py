"""CF chapter 9 ``timeSeries`` read/write for a SamplingDataset (issue #1758).

Implemented to the **specification**, not to any one producer's files. No CF ``timeSeries`` file
written by other software is available here, so these tests prove the writer and reader agree with
each other and that the on-disk result carries what CF requires (``featureType``, a
``cf_role="timeseries_id"`` instance variable, the right dimensions per layout). They cannot prove
the reader handles third-party output -- that gap is tracked separately.

All four CF layouts round-trip. The two ragged forms differ only in how an observation is tied to
its station: contiguous by per-station row counts, indexed by a per-observation station index.
"""

import numpy as np
import pytest
from osgeo import gdal

from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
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
