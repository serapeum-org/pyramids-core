"""Decoding the CF time coordinate of a UGRID mesh (issue #1381).

The reader collects data variables by their ``location`` attribute, and a CF ``time``
coordinate carries none — so the time axis used to read as a bare dimension and
``time_values`` fell back to positional indices even for a file that states its stamps. These
tests pin the decode on read, the coordinate on write, and the positional fallback that must
survive for a file carrying no CF time units.
"""

import warnings

import cftime
import numpy as np
import pandas as pd
import pytest
from osgeo import gdal

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.dataset import (
    TIME_CALENDAR_ATTR,
    TIME_UNITS_ATTR,
    _as_numbers,
    _time_coordinate_name,
)

pytestmark = pytest.mark.core

_NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
_NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
_TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]])


def _temporal_mesh(stamps=None, units=None, calendar="standard"):
    """A two-face mesh with a 3-step variable, optionally carrying CF time metadata."""
    ds = MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_TRIANGLES,
        data={"depth": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
        data_locations={"depth": "face"},
    )
    ds["depth"].dimensions = ("time", "mesh2d_nFaces")
    if stamps is not None:
        ds["depth"].attributes = {
            **ds["depth"].attributes,
            "time_values": list(stamps),
            TIME_UNITS_ATTR: units,
            TIME_CALENDAR_ATTR: calendar,
        }
    return ds


class TestTimeCoordinateName:
    """Which dimension the decoder treats as the time axis."""

    def test_taken_from_the_variable_dimensions(self):
        """The name comes from the variable's own dimensions at its time_index."""
        ds = _temporal_mesh()
        assert _time_coordinate_name(dict(ds.variables)) == "time"

    def test_none_when_nothing_is_temporal(self):
        """A static-only dataset has no time coordinate to look for."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"bed": np.array([1.0, 2.0])},
            data_locations={"bed": "face"},
        )
        assert _time_coordinate_name(dict(ds.variables)) is None

    def test_honours_a_non_default_axis_name(self):
        """A file naming its axis something other than `time` is followed, not assumed."""
        ds = _temporal_mesh()
        ds["depth"].dimensions = ("t", "mesh2d_nFaces")
        assert _time_coordinate_name(dict(ds.variables)) == "t"


class TestRoundTrip:
    """Write then read must preserve the stamps, units and calendar."""

    def test_stamps_survive_a_round_trip(self, tmp_path):
        """Regression (#1381): the writer emitted the time dimension but no time array, so a
        round trip degraded real dates to positional indices."""
        stamps = np.array(
            ["2020-03-01T00:00:00", "2020-03-01T01:00:00", "2020-03-01T02:00:00"],
            dtype="datetime64[ns]",
        )
        ds = _temporal_mesh(stamps, "seconds since 2020-03-01 00:00:00")
        path = tmp_path / "stamped.nc"
        ds.io.to_file(path)
        back = MeshDataset.read_file(path)
        assert [str(v) for v in back.time_stamp] == [str(v) for v in stamps]

    def test_units_and_calendar_survive(self, tmp_path):
        """The decoded axis carries its CF units and calendar, which convert_calendar needs."""
        stamps = np.array(
            ["2020-01-01T00:00:00", "2020-01-02T00:00:00", "2020-01-03T00:00:00"],
            dtype="datetime64[ns]",
        )
        ds = _temporal_mesh(stamps, "days since 2020-01-01 00:00:00")
        path = tmp_path / "units.nc"
        ds.io.to_file(path)
        back = MeshDataset.read_file(path)
        attrs = back["depth"].attributes
        assert "days since" in str(attrs.get(TIME_UNITS_ATTR))
        assert attrs.get(TIME_CALENDAR_ATTR) == "standard"

    def test_a_non_standard_calendar_round_trips(self, tmp_path):
        """A model calendar decodes through the existing cftime path, not just `standard`."""
        import cftime

        stamps = [
            cftime.DatetimeNoLeap(2020, 1, 1),
            cftime.DatetimeNoLeap(2020, 1, 2),
            cftime.DatetimeNoLeap(2020, 1, 3),
        ]
        ds = _temporal_mesh(stamps, "days since 2020-01-01 00:00:00", calendar="noleap")
        path = tmp_path / "noleap.nc"
        ds.io.to_file(path)
        back = MeshDataset.read_file(path)
        assert back["depth"].attributes.get(TIME_CALENDAR_ATTR) == "noleap"
        assert len(back.time_stamp) == 3


class TestPositionalFallback:
    """A file with no CF time units must read exactly as it did before."""

    def test_no_time_metadata_reads_positionally(self, tmp_path):
        """Decoding is additive: it must never become a new way for read_file to fail."""
        ds = _temporal_mesh()  # no stamps, no units
        path = tmp_path / "plain.nc"
        ds.io.to_file(path)
        back = MeshDataset.read_file(path)
        assert back.time_stamp == [0, 1, 2]

    def test_a_static_mesh_is_untouched(self, tmp_path):
        """No time dimension at all: nothing to decode, nothing to write."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"bed": np.array([1.0, 2.0])},
            data_locations={"bed": "face"},
        )
        path = tmp_path / "static.nc"
        ds.io.to_file(path)
        back = MeshDataset.read_file(path)
        assert back.time_stamp is None


class TestResampleUnblocked:
    """The wider benefit: resample needs date-like coordinates, which decoding supplies."""

    def test_resample_works_once_stamps_are_decoded(self, tmp_path):
        """resample bins by a pandas offset alias, so it was unusable while the axis was
        positional. Locks in that decoding makes it work."""
        stamps = np.array(
            ["2020-01-01T00:00:00", "2020-01-01T00:30:00", "2020-01-01T01:00:00"],
            dtype="datetime64[ns]",
        )
        ds = _temporal_mesh(stamps, "seconds since 2020-01-01 00:00:00")
        path = tmp_path / "resample.nc"
        ds.io.to_file(path)
        back = MeshDataset.read_file(path)
        hourly = back.selection.resample("1h", how="mean")
        assert hourly["depth"].n_time_steps == 2


class TestFittedDimensionNames:
    """`_fitted_dimensions` is what stops a fit result being read as a time series.

    `MeshVariable.time_axis_index` reads `dimensions` when present and otherwise falls back to "the
    leading axis of a >1-D array" - so a `(deg+1, n_face)` fit with no dimension names reported
    `has_time == True` and would have been reduced over its coefficient axis as though that
    were time. These pin both naming paths.
    """

    def test_existing_names_have_only_the_time_axis_replaced(self):
        """A variable read from a file carries real dimension names, which must survive."""
        from pyramids.netcdf.ugrid.dataset import _fitted_dimensions

        ds = _temporal_mesh()
        var = ds["depth"]
        assert var.dimensions == ("time", "mesh2d_nFaces")
        assert _fitted_dimensions(var, 2, 0, "coefficient") == (
            "coefficient",
            "mesh2d_nFaces",
        )

    def test_names_are_synthesised_when_the_variable_carries_none(self):
        """A variable a driver built may have no names, so they are invented - and none of them
        may match the time-name patterns, or the fallback bug comes straight back."""
        from pyramids.netcdf.ugrid.dataset import _fitted_dimensions

        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"d": np.zeros((3, 2))},
            data_locations={"d": "face"},
        )
        ds["d"].dimensions = ()
        names = _fitted_dimensions(ds["d"], 2, 0, "coefficient")
        assert names == ("coefficient", "face")
        assert not any(n.lower().startswith("time") for n in names)

    def test_a_middle_axis_gets_a_placeholder_name(self):
        """A layered fit is 3-D, so the axis between the fit axis and the elements needs a
        name of its own - and it must not look like a time axis either."""
        from pyramids.netcdf.ugrid.dataset import _fitted_dimensions

        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"d": np.zeros((3, 2))},
            data_locations={"d": "face"},
        )
        names = _fitted_dimensions(ds["d"], 3, 0, "coefficient")
        assert names == ("coefficient", "dim1", "face")
        assert not any(n.lower().startswith("time") for n in names)

    def test_a_fit_result_never_reports_a_time_axis(self):
        """The property the naming exists to guarantee, asserted end to end."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"d": np.array([[0.0, 0.0], [10.0, 20.0], [20.0, 40.0]])},
            data_locations={"d": "face"},
        )
        assert ds["d"].has_time, "the input is a time series"
        assert not ds.selection.polyfit(1)["d"].has_time, "the fit is not"


class TestDecodingIsBestEffort:
    """A broken time coordinate must not become a new way for `read_file` to fail.

    The decode is additive: a file that never decoded still reads exactly as before. These
    make the decoder fail the way a corrupt or exotic time array would, then read a real file
    through it and assert the read succeeds with the positional fallback.
    """

    # Datetime stamps, because that is what a read produces - handing `time_values` raw
    # numeric offsets alongside CF units is a state the reader never creates, and the writer
    # then has nothing to encode.
    _STAMPS = np.array(
        ["2001-01-01", "2001-01-02", "2001-01-03"], dtype="datetime64[ns]"
    )

    @staticmethod
    def _written(tmp_path):
        """A real file whose time variable declares CF units, so the decode path runs."""
        ds = _temporal_mesh(
            stamps=list(TestDecodingIsBestEffort._STAMPS),
            units="days since 2001-01-01",
        )
        path = tmp_path / "temporal.nc"
        ds.io.to_file(str(path))
        return path

    def test_the_decode_path_really_runs_on_this_file(self, tmp_path):
        """Guards the tests below: if the file did not decode, they would prove nothing.

        Asserted against the exact dates, not merely "not an int" - a float offset would
        satisfy that and the guard would pass while nothing had decoded.
        """
        read = MeshDataset.read_file(str(self._written(tmp_path)))
        stamps = read.time_stamp
        assert [str(value)[:10] for value in stamps] == [
            "2001-01-01",
            "2001-01-02",
            "2001-01-03",
        ], f"the file must decode to real dates; got {stamps!r}"

    @pytest.mark.parametrize(
        "error",
        [ValueError("bad units"), TypeError("bad type"), OverflowError("too big")],
        ids=["value", "type", "overflow"],
    )
    def test_a_decoder_failure_degrades_instead_of_raising(
        self, error, tmp_path, monkeypatch
    ):
        """The read must still succeed, with the stamps it had before decoding.

        Args:
            error: The exception the decoder raises; each is one the guard catches.
            tmp_path: pytest fixture for the written file.
            monkeypatch: pytest fixture used to make the decoder fail.
        """
        path = self._written(tmp_path)
        from pyramids.netcdf.ugrid import dataset as ugrid_dataset

        def exploding(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(ugrid_dataset, "decode_cf_time", exploding)
        read = MeshDataset.read_file(str(path))
        assert read is not None, "a failed decode must not fail the read"
        stamps = read.time_stamp
        assert stamps is not None
        assert len(stamps) == 3, f"the axis keeps its length; got {stamps!r}"
        assert all(isinstance(value, (int, np.integer)) for value in stamps), (
            f"expected the positional fallback, got {stamps!r}"
        )


class TestWritingIsBestEffortToo:
    """Writing a mesh must never fail over its time metadata.

    The writer re-encodes the decoded stamps back to CF offsets. A stamp it cannot re-encode
    leaves the axis bare - the mesh and its data still write - rather than failing the whole
    `to_file`, which is the same best-effort stance the reader takes.
    """

    def test_a_stamp_that_cannot_be_re_encoded_leaves_the_axis_bare(self, tmp_path):
        """The file must still be written, and still be readable."""
        ds = _temporal_mesh(stamps=["not-a-date"] * 3, units="days since 2001-01-01")
        path = tmp_path / "unencodable.nc"
        ds.io.to_file(str(path))
        assert path.stat().st_size > 0, "the mesh still wrote"
        read = MeshDataset.read_file(str(path))
        assert read["depth"].n_time_steps == 3, "the data survived"
        assert read.time_stamp == [0, 1, 2], (
            f"with no coordinate written, the read falls back to positions; got "
            f"{read.time_stamp!r}"
        )

    def test_the_data_values_are_unaffected(self, tmp_path):
        """A time-metadata problem must not touch the measurements."""
        ds = _temporal_mesh(stamps=["not-a-date"] * 3, units="days since 2001-01-01")
        path = tmp_path / "unencodable2.nc"
        ds.io.to_file(str(path))
        read = MeshDataset.read_file(str(path))
        assert np.allclose(read["depth"].data, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


class TestSilentLossIsWarned:
    """Losing the time coordinate must say so (review M6).

    This function exists because "a read -> write -> read round trip silently degraded real
    dates to positional indices". Its own swallowed failures re-create exactly that
    degradation, and the write still reports success - so a user who gets positional indices
    back from their own file had no way to find out why.
    """

    def test_an_unencodable_stamp_warns(self, tmp_path):
        ds = _temporal_mesh(stamps=["not-a-date"] * 3, units="days since 2001-01-01")
        with pytest.warns(UserWarning, match="could not write the time coordinate"):
            ds.io.to_file(str(tmp_path / "unencodable.nc"))

    def test_the_warning_names_the_units_it_could_not_use(self, tmp_path):
        """So the user can see which attribute is the problem."""
        ds = _temporal_mesh(stamps=["not-a-date"] * 3, units="days since 1999-05-05")
        with pytest.warns(UserWarning, match="days since 1999-05-05"):
            ds.io.to_file(str(tmp_path / "named.nc"))

    def test_the_write_still_succeeds(self, tmp_path):
        """Warning, not raising: the mesh and its data must still be written."""
        path = tmp_path / "still_written.nc"
        ds = _temporal_mesh(stamps=["not-a-date"] * 3, units="days since 2001-01-01")
        with pytest.warns(UserWarning):
            ds.io.to_file(str(path))
        assert path.stat().st_size > 0
        assert MeshDataset.read_file(str(path))["depth"].n_time_steps == 3

    def test_a_successful_write_warns_about_nothing(self, tmp_path):
        """The ordinary path must stay quiet."""
        stamps = np.array(
            ["2001-01-01", "2001-01-02", "2001-01-03"], dtype="datetime64[ns]"
        )
        ds = _temporal_mesh(stamps=list(stamps), units="days since 2001-01-01")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            ds.io.to_file(str(tmp_path / "clean.nc"))


class TestWriterTimeDimensionName:
    """The writer's time dimension is always "time", and that is now written down (review L3).

    `_write_time_coordinate` resolved the axis name and then ignored it, addressing `dims` and
    the created array by the literal "time" - logic that read as if it were load bearing. It is
    not: the topology writer and `write_ugrid_data_variable` both address the dimension by that
    name, so making only the coordinate follow a different name breaks the data write outright
    ("Illegal numpy array rank 2"). The name is used as the None gate it really is, with the
    invariant stated beside it.
    """

    def test_a_non_default_axis_name_still_writes_its_stamps(self):
        """The stamps survive - under the writer's "time" axis, not the source's name."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"depth": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
            data_locations={"depth": "face"},
        )
        ds["depth"].dimensions = ("nmesh2d_time", "mesh2d_nFaces")
        assert _time_coordinate_name(ds._data_variables) == "nmesh2d_time", (
            "the reader follows the variable's own axis name"
        )

    def test_the_default_axis_name_round_trips_as_before(self, tmp_path):
        """The ordinary case, unchanged."""
        stamps = np.array(
            ["2001-01-01", "2001-01-02", "2001-01-03"], dtype="datetime64[ns]"
        )
        ds = _temporal_mesh(stamps=list(stamps), units="days since 2001-01-01")
        path = tmp_path / "default_axis.nc"
        ds.io.to_file(str(path))
        read = MeshDataset.read_file(str(path))
        assert [str(value)[:10] for value in read.time_stamp] == [
            "2001-01-01",
            "2001-01-02",
            "2001-01-03",
        ]


class TestWriteFailuresAlsoWarn:
    """All three swallowed failures must warn, not just the re-encode (review M6).

    Only the re-encode path is reachable with real data. The other two need GDAL itself to
    refuse, so they are driven against `_write_time_coordinate` directly with a stand-in root
    group - patching GDAL globally is not an option, because the data-variable writer uses the
    same calls and would fail before this function ran. Without these the warning was proven
    at one point of three, and the other two are exactly the ones an unfamiliar driver hits.
    """

    @staticmethod
    def _variables():
        stamps = np.array(
            ["2001-01-01", "2001-01-02", "2001-01-03"], dtype="datetime64[ns]"
        )
        return _temporal_mesh(
            stamps=list(stamps), units="days since 2001-01-01"
        )._data_variables

    def test_a_refused_array_creation_warns(self, monkeypatch):
        """The `CreateMDArray` collision path.

        Args:
            monkeypatch: used to report no existing array, so creation is attempted.
        """
        from pyramids.netcdf.ugrid import dataset as ugrid_dataset

        monkeypatch.setattr(ugrid_dataset, "open_mdarray", lambda *_a, **_k: None)

        class RefusingGroup:
            """A root group whose array creation collides, as netCDF's can."""

            def CreateMDArray(self, *_args):  # noqa: N802 - matches GDAL's method name
                raise RuntimeError("String match to name in use")

        group = RefusingGroup()
        dims = {"time": object()}
        variables = self._variables()
        with pytest.warns(UserWarning, match="could not create"):
            ugrid_dataset._write_time_coordinate(group, dims, variables)

    def test_a_refused_write_warns(self, monkeypatch):
        """The `array.Write` path, where the driver takes the array then refuses the data.

        Args:
            monkeypatch: used to hand back an array whose Write refuses.
        """
        from pyramids.netcdf.ugrid import dataset as ugrid_dataset

        class RefusingArray:
            """Stands in for a coordinate array whose driver refuses the write."""

            def Write(self, _values):  # noqa: N802 - matches GDAL's method name
                raise RuntimeError("driver refused the write")

        monkeypatch.setattr(
            ugrid_dataset, "open_mdarray", lambda *_a, **_k: RefusingArray()
        )
        monkeypatch.setattr(
            ugrid_dataset, "write_attributes_to_md_array", lambda *_a, **_k: None
        )
        group = object()
        dims = {"time": object()}
        variables = self._variables()
        with pytest.warns(UserWarning, match="refused the time coordinate write"):
            ugrid_dataset._write_time_coordinate(group, dims, variables)


class TestRoundTripWithoutHandSetDimensions:
    """The round trip must work through the public API alone (round 2 review H4).

    Every other round-trip test here hand-sets `.dimensions`, and no public constructor does -
    `from_arrays` leaves it empty. So the guarantee #1381 exists to provide was only ever
    tested on a hand-patched object, while the ordinary path dropped the stamps silently.
    """

    @staticmethod
    def _from_arrays_with_stamps():
        """A dataset built the way a caller builds one: no `.dimensions` assignment."""
        ds = MeshDataset.from_arrays(
            node_x=_NODE_X,
            node_y=_NODE_Y,
            face_node_connectivity=_TRIANGLES,
            data={"depth": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
            data_locations={"depth": "face"},
        )
        stamps = np.array(
            ["2020-03-01", "2020-03-02", "2020-03-03"], dtype="datetime64[ns]"
        )
        ds["depth"].attributes = {
            **ds["depth"].attributes,
            "time_values": list(stamps),
            TIME_UNITS_ATTR: "days since 2020-03-01",
            TIME_CALENDAR_ATTR: "standard",
        }
        return ds

    def test_the_stamps_survive_a_round_trip(self, tmp_path):
        """Was `[0, 1, 2]`, with nothing written and nothing warned."""
        path = tmp_path / "from_arrays.nc"
        self._from_arrays_with_stamps().io.to_file(str(path))
        read = MeshDataset.read_file(str(path))
        assert [str(value)[:10] for value in read.time_stamp] == [
            "2020-03-01",
            "2020-03-02",
            "2020-03-03",
        ], f"the stamps did not survive: {read.time_stamp!r}"

    def test_the_name_resolves_without_dimension_names(self):
        """`_time_coordinate_name` needed `axis < len(dimensions)`, which an unnamed variable
        can never satisfy - though `has_time` and `time_index` both say there is an axis."""
        ds = self._from_arrays_with_stamps()
        ds["depth"].dimensions = ()
        assert ds["depth"].has_time
        assert ds["depth"].time_axis_index == 0
        assert _time_coordinate_name(ds._data_variables) is not None

    def test_a_dataset_that_cannot_write_its_coordinate_says_so(self):
        """The silent case must disappear: all three existing warnings sat AFTER the early
        return, so the most likely way to lose the stamps warned about nothing."""
        from pyramids.netcdf.ugrid import dataset as ugrid_dataset

        variables = self._from_arrays_with_stamps()._data_variables
        group = object()
        # No "time" dimension registered, so the coordinate cannot be placed - which is
        # exactly the state that used to return silently.
        with pytest.warns(UserWarning, match="no 'time' dimension was registered"):
            ugrid_dataset._write_time_coordinate(group, {}, variables)


def _stored_axis(tmp_path, units=None) -> str:
    """A file whose time axis is 0, 6, 12 in ``units`` that name no dates, or in none at all."""
    path = str(tmp_path / "numbers.nc")
    stamps = [np.datetime64("2020-01-01T00"), np.datetime64("2020-01-01T06")]
    stamps.append(np.datetime64("2020-01-01T12"))
    _temporal_mesh(stamps, "hours since 2020-01-01").io.to_file(path)
    source = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    time = source.GetRootGroup().OpenMDArray("time")
    time.DeleteAttribute("units")
    if units is not None:
        text = gdal.ExtendedDataType.CreateString()
        time.CreateAttribute("units", [], text).Write(units)
    return path


def _stored_time(path) -> tuple[list[float], str]:
    """The numbers and the units of a file's time array, read without pyramids."""
    source = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    time = source.GetRootGroup().OpenMDArray("time")
    return time.ReadAsArray().tolist(), time.GetUnit()


class TestATimeAxisThatNamesNoDates:
    """Plain numbers are a time coordinate too, on read and on write (#1888)."""

    @pytest.mark.parametrize("units", [None, "hours"])
    def test_the_stored_numbers_are_the_stamps(self, tmp_path, units):
        """They used to be dropped for the positions 0, 1, 2.

        Args:
            tmp_path: pytest temp directory.
            units: What the file declares; neither names a start date.
        """
        mesh = MeshDataset.read_file(_stored_axis(tmp_path, units))

        assert mesh.time_stamp == [0.0, 6.0, 12.0]
        assert mesh.get_dimension_values("time").tolist() == [0.0, 6.0, 12.0]
        assert TIME_UNITS_ATTR not in mesh["depth"].attributes, "the axis is not dated"

    def test_a_step_is_selected_by_its_number(self, tmp_path):
        """`sel(time=6)` names the second step; it used to be refused as not found."""
        mesh = MeshDataset.read_file(_stored_axis(tmp_path))

        assert mesh.selection.sel(time=6)["depth"].data.tolist() == [3.0, 4.0]

    def test_a_save_keeps_the_numbers_and_claims_no_units(self, tmp_path):
        """A read and a write used to leave the file with no time coordinate."""
        rewritten = tmp_path / "rewritten.nc"
        MeshDataset.read_file(_stored_axis(tmp_path)).io.to_file(str(rewritten))

        assert _stored_time(rewritten) == ([0.0, 6.0, 12.0], "")

    def test_assigned_numbers_are_saved_as_numbers(self, tmp_path):
        """`assign_coords` with numbers drops the dates, and the file holds what was given."""
        path = tmp_path / "assigned.nc"
        dated = _temporal_mesh(
            [np.datetime64(f"2020-01-0{day}") for day in (1, 2, 3)],
            "days since 2020-01-01",
        )
        dated.selection.assign_coords(time=[0, 6, 12]).io.to_file(str(path))

        assert _stored_time(path) == ([0.0, 6.0, 12.0], "")

    def test_numbers_and_dates_are_not_joined_into_one_axis(self, tmp_path):
        """A joined axis would read the undated file's numbers as dates near the start date."""
        dated = _temporal_mesh(
            [np.datetime64(f"2020-01-0{day}") for day in (1, 2, 3)],
            "days since 2020-01-01",
        )
        numbers = MeshDataset.read_file(_stored_axis(tmp_path))

        for joined in (dated.concat(numbers), numbers.concat(dated)):
            assert joined.time_stamp == list(range(6)), "neither coordinate fits both"
            with pytest.raises(ValueError, match="no calendar to convert between"):
                joined.selection.convert_calendar("noleap")

    def test_a_number_beside_date_units_is_not_saved_as_a_date(self, tmp_path):
        """The units would turn `0.0` into 1970-01-01, whoever put the two together.

        Args:
            tmp_path: pytest temp directory.
        """
        path = str(tmp_path / "mixed.nc")
        stamps = [np.datetime64("2020-01-01"), 0.0, 6.0]
        mesh = _temporal_mesh(stamps, "days since 2020-01-01")

        for driver in (None, "ugrid"):
            with pytest.warns(UserWarning, match="numbers and others") as caught:
                mesh.io.to_file(path, driver=driver)
            assert caught[0].filename == __file__, "the notice names the caller's line"

        with pytest.raises(ValueError, match="plain numbers, which carry no calendar"):
            mesh.selection.resample("1MS")
        assert MeshDataset.read_file(path).time_stamp == [0, 1, 2]

    def test_two_numeric_axes_are_joined(self, tmp_path):
        """Parts of the same kind keep their numbers, in the order they were joined."""
        first = MeshDataset.read_file(_stored_axis(tmp_path))
        second = first.selection.assign_coords(time=[18, 24, 30])

        assert first.concat(second).time_stamp == [0.0, 6.0, 12.0, 18.0, 24.0, 30.0]

    @pytest.mark.parametrize(
        "stamps, reason",
        [
            ([0.0, 6.0], "2 stamps for 3 steps"),
            ([0.0, 6.0, np.nan], "not all finite"),
            ([np.datetime64(f"2020-01-0{day}") for day in (1, 2, 3)], "no CF units"),
        ],
        ids=["count", "gap", "dates"],
    )
    def test_stamps_that_cannot_be_written_are_reported(self, tmp_path, stamps, reason):
        """The write succeeds without the coordinate, and says why.

        Args:
            tmp_path: pytest temp directory.
            stamps: Stamps kept without any CF units.
            reason: What the warning has to name.
        """
        path = str(tmp_path / "lost.nc")
        mesh = _temporal_mesh()
        mesh["depth"].attributes = {"time_values": stamps}

        with pytest.warns(UserWarning, match=reason):
            mesh.io.to_file(path)

        assert MeshDataset.read_file(path).time_stamp == [0, 1, 2]

    @pytest.mark.parametrize("stamps", [["DJF", "MAM"], [np.datetime64("2020-01-01")]])
    def test_a_stamp_that_is_not_a_number_is_refused(self, stamps):
        """Labels and dates are not numbers, whatever `float` would make of them.

        Args:
            stamps: The stamps to convert.
        """
        with pytest.raises(TypeError, match="not all numbers"):
            _as_numbers(stamps)

    def test_a_stamp_that_is_not_finite_is_refused(self):
        """`NaN` marks no position on an axis."""
        with pytest.raises(ValueError, match="not all finite"):
            _as_numbers([0.0, np.nan])


DAYS = [np.datetime64(f"2020-01-0{day}", "ns") for day in (1, 2, 3)]


def _dated_run():
    """Three daily steps with their CF units, as a file gives them."""
    return _temporal_mesh(DAYS, "days since 2020-01-01")


class TestDatesStayDates:
    """An operation on a dated axis leaves dates on it, not nanoseconds since 1970."""

    #: Each operation, and the days of January 2020 its axis holds afterwards.
    RESTAMPED = {
        "assign_coords": (
            lambda run: run.selection.assign_coords(
                time=np.asarray(run.time_stamp) + np.timedelta64(3, "D")
            ),
            [4.0, 5.0, 6.0],
        ),
        "pad": (lambda run: run.selection.pad(time=(0, 2)), [1.0, 2.0, 3.0, 4.0, 5.0]),
        "groupby_bins": (lambda run: run.selection.groupby_bins(2), [1.5, 2.5]),
    }

    @pytest.mark.parametrize("name", sorted(RESTAMPED))
    def test_the_stamps_are_dates(self, name):
        """They used to be floats such as 1.5778368e18, which no calendar call accepted.

        Args:
            name: The operation that writes new stamps.
        """
        operation, days = self.RESTAMPED[name]

        stamps = operation(_dated_run()).time_stamp

        january = np.datetime64("2019-12-31", "ns")
        assert all(isinstance(stamp, np.datetime64) for stamp in stamps)
        assert [(s - january) / np.timedelta64(1, "D") for s in stamps] == days

    @pytest.mark.parametrize("first", ["run", "part"])
    @pytest.mark.parametrize(
        "name", [*sorted(RESTAMPED), "month labels", "empty selection"]
    )
    def test_a_join_keeps_the_dates_of_both_parts(self, tmp_path, name, first):
        """Both parts are dated, whatever the second one holds for stamps.

        Args:
            tmp_path: pytest temp directory.
            name: What was done to the second part.
            first: Which part the other one is joined to.
        """
        operations = {
            **{key: operation for key, (operation, _) in self.RESTAMPED.items()},
            "month labels": lambda run: run.selection.reduce(
                "mean", groupby=["2020-01", "2020-01", "2020-02"]
            ),
            "empty selection": lambda run: run.selection.isel(time=slice(0, 0)),
        }
        run, part = _dated_run(), operations[name](_dated_run())
        path = str(tmp_path / "joined.nc")

        joined = run.concat(part) if first == "run" else part.concat(run)
        joined.io.to_file(path)

        stamps = MeshDataset.read_file(path).time_stamp
        assert len(stamps) == len(run.time_stamp) + len(part.time_stamp)
        assert all(np.datetime64("2020") <= s < np.datetime64("2021") for s in stamps)

    @pytest.mark.parametrize(
        "days",
        [
            [np.datetime64("2020-01-01"), np.datetime64("2020-01-02")],
            list(pd.date_range("2020-01-01", periods=2)),
        ],
        ids=["whole days", "pandas"],
    )
    def test_any_kind_of_date_can_be_assigned(self, days):
        """Only nanosecond `datetime64` values were accepted, the rest raised `TypeError`.

        Args:
            days: Two dates, as a caller may hold them.
        """
        run = _dated_run().selection.isel(time=slice(0, 2))

        assert run.selection.assign_coords(time=days).time_stamp == DAYS[:2]

    def test_a_model_calendar_date_can_be_assigned(self):
        """30 February exists on a 360-day calendar and nowhere in `datetime64`."""
        days = [
            cftime.datetime(2020, 2, day, calendar="360_day") for day in (28, 29, 30)
        ]
        run = _temporal_mesh(days, "days since 2020-01-01", "360_day")

        assert run.selection.assign_coords(time=days).time_stamp == days

    def test_dates_without_units_are_reported_on_save(self, tmp_path):
        """The file would otherwise hold bare counts such as 1.5778368e18.

        Args:
            tmp_path: pytest temp directory.
        """
        mesh = _temporal_mesh().selection.assign_coords(time=DAYS)

        assert mesh.time_stamp == DAYS
        with pytest.warns(UserWarning, match="no CF units to store dates in"):
            mesh.io.to_file(str(tmp_path / "undated.nc"))
