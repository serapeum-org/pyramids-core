"""The file, size and dimension members `MeshDataset` shares with `NetCDFBase` (#1856)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pyramids.base.vertical import LayerCoordinate
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR

pytestmark = pytest.mark.core

#: The committed UGRID fixture: a node and an edge variable, no time axis.
MESH = "tests/data/netcdf/ugrid/ugrid.nc"
#: Two triangles sharing an edge: 4 nodes, 2 faces, 5 edges.
SQUARE = {
    "node_x": np.array([0.0, 1.0, 1.0, 0.0]),
    "node_y": np.array([0.0, 0.0, 1.0, 1.0]),
    "face_node_connectivity": np.array([[0, 1, 2], [0, 2, 3]]),
}


@pytest.fixture
def built() -> MeshDataset:
    """A mesh built in memory with a static, a temporal and a node variable."""
    return MeshDataset.from_arrays(
        **SQUARE,
        data={
            "area": np.array([0.5, 0.5]),
            "depth": np.arange(6, dtype="float32").reshape(3, 2),
            "level": np.arange(4, dtype="int16"),
        },
        data_locations={"level": "node"},
    )


@pytest.fixture
def dated(built, tmp_path) -> MeshDataset:
    """The same mesh read back from a file whose steps are 0, 6 and 12 hours."""
    built["depth"].attributes = {
        "time_values": list(
            np.array(
                ["2020-01-01T00", "2020-01-01T06", "2020-01-01T12"], "datetime64[ns]"
            )
        ),
        TIME_UNITS_ATTR: "hours since 2020-01-01",
        TIME_CALENDAR_ATTR: "standard",
    }
    path = tmp_path / "dated.nc"
    built.io.to_file(path)
    return MeshDataset.read_file(path)


@pytest.fixture
def layered() -> MeshDataset:
    """Two layers of salinity, and a velocity on the three interfaces around them."""
    mesh = MeshDataset.from_arrays(
        **SQUARE, data={"flux": np.zeros((3, 2)), "salt": np.zeros((2, 2))}
    )
    mesh["flux"].dimensions = ("interface", "mesh2d_nFaces")
    mesh["salt"].dimensions = ("layer", "mesh2d_nFaces")
    mesh._layer_coordinate = LayerCoordinate(values=np.array([-0.75, -0.25]))
    return mesh


class TestAConstructedMeshNamesItsDimensions:
    """A mesh built from arrays gives its axes the names the writer puts on disk."""

    def test_each_location_and_rank_is_named(self, built):
        """The element axis follows the location and a leading axis is time."""
        assert built["area"].dimensions == ("mesh2d_nFaces",)
        assert built["depth"].dimensions == ("time", "mesh2d_nFaces")
        assert built["level"].dimensions == ("mesh2d_nNodes",)

    def test_the_names_match_the_file_it_writes(self, built, tmp_path):
        """Reading the written file back gives the same names."""
        path = tmp_path / "mesh.nc"
        built.io.to_file(path)
        back = MeshDataset.read_file(path)
        assert {n: v.dimensions for n, v in back.variables.items()} == {
            n: v.dimensions for n, v in built.variables.items()
        }

    def test_an_axis_that_is_neither_time_nor_elements_names_its_variable(self):
        """The time axis stays the first one, as it was for an unnamed variable."""
        mesh = MeshDataset.from_arrays(**SQUARE, data={"salt": np.zeros((3, 4, 2))})
        assert mesh["salt"].dimensions == ("time", "salt_dim1", "mesh2d_nFaces")
        assert mesh["salt"].time_axis_index == 0

    def test_the_axis_left_after_taking_a_step_is_not_time(self):
        """Once the time axis is gone, the one before the elements reads as layers."""
        mesh = MeshDataset.from_arrays(**SQUARE, data={"salt": np.zeros((3, 4, 2))})
        step = mesh.selection.isel(time=0)
        assert not step["salt"].has_time
        assert step.n_layer == 4

    def test_a_variable_named_like_time_does_not_lend_its_middle_axis_the_name(self):
        """`residence_time_dim1` would read as a time axis once the real one is gone."""
        mesh = MeshDataset.from_arrays(
            **SQUARE, data={"residence_time": np.zeros((3, 4, 2))}
        )
        assert mesh["residence_time"].dimensions[1] == "dim1_residencetime"
        assert not mesh.selection.isel(time=0)["residence_time"].has_time

    def test_two_such_variables_do_not_share_an_axis(self):
        """Their middle axes may differ in length, so one name for both would conflict."""
        mesh = MeshDataset.from_arrays(
            **SQUARE,
            data={
                "residence_time": np.zeros((3, 4, 2)),
                "travel_time": np.zeros((3, 5, 2)),
            },
        )
        assert mesh.dimension_sizes["dim1_residencetime"] == 4
        assert mesh.dimension_sizes["dim1_traveltime"] == 5

    def test_a_scalar_variable_has_no_axis_to_name(self):
        """A 0-d array gets no names rather than an element axis it does not have."""
        mesh = MeshDataset.from_arrays(**SQUARE, data={"total": np.array(3.0)})
        assert mesh["total"].dimensions == ()

    def test_a_1d_network_uses_its_own_mesh_name(self):
        """`from_mesh1d` names its axes for `mesh1d`, not the 2D default."""
        mesh = MeshDataset.from_mesh1d(
            node_x=np.array([0.0, 1.0, 2.0]),
            node_y=np.zeros(3),
            edge_node_connectivity=np.array([[0, 1], [1, 2]]),
            data={"flow": np.zeros((4, 2))},
            data_locations={"flow": "edge"},
        )
        assert mesh["flow"].dimensions == ("time", "mesh1d_nEdges")

    def test_an_added_variable_is_named_too(self, built):
        """`with_variable` follows the same rule, on the receiver's mesh name."""
        added = built.variables.with_variable("wet", np.ones((3, 4)), location="node")
        assert added["wet"].dimensions == ("time", "mesh2d_nNodes")


class TestFileName:
    """`file_name` says where the data came from, and only that."""

    def test_a_read_mesh_reports_the_path_it_was_given(self):
        """The path is returned as passed, and a derivation keeps it."""
        mesh = MeshDataset.read_file(MESH)
        assert Path(mesh.file_name) == Path(MESH)
        assert mesh.copy().file_name == mesh.file_name

    def test_a_mesh_built_in_memory_has_none(self, built):
        """There is no source file to name."""
        assert built.file_name is None

    def test_a_mesh_read_from_bytes_has_none(self, built):
        """The in-memory buffer is gone once `from_bytes` returns, so its path is not reported."""
        assert MeshDataset.from_bytes(built.io.to_bytes()).file_name is None


class TestFileNameOfJoinedMeshes:
    """A mesh joined from several files has no one source file."""

    @pytest.fixture
    def parts(self, built, tmp_path) -> list[MeshDataset]:
        """Two files holding the same mesh and variables."""
        paths = [tmp_path / "a.nc", tmp_path / "b.nc"]
        for path in paths:
            built.io.to_file(path)
        return [MeshDataset.read_file(path) for path in paths]

    def test_concat_and_open_mfdataset_name_no_file(self, parts):
        """Naming the first file would claim it holds every step."""
        assert parts[0].concat(parts[1]).file_name is None
        joined = MeshDataset.open_mfdataset([part.file_name for part in parts])
        assert joined.file_name is None

    def test_merge_names_no_file(self, parts):
        """The variables come from two files."""
        assert parts[0].merge(parts[1], compat="override").file_name is None

    def test_parts_of_one_file_keep_its_name(self, parts):
        """Splitting a mesh and joining it again still points at the one file."""
        mesh = parts[0]
        halves = [
            mesh.selection.isel(time=slice(0, 1)),
            mesh.selection.isel(time=slice(1, 3)),
        ]
        assert halves[0].concat(halves[1]).file_name == mesh.file_name


class TestNbytes:
    """`nbytes` sizes the data variables from shape and dtype."""

    def test_the_fixture_is_140408_bytes(self):
        """8916 float64 nodes and 17270 int32 edges, sized without reading them."""
        mesh = MeshDataset.read_file(MESH)
        assert mesh.nbytes == 8916 * 8 + 17270 * 4 == 140408
        assert all(v._data is None for v in mesh.variables.values())

    def test_mixed_dtypes_are_summed(self, built):
        """float64 x 2, float32 x 6 and int16 x 4."""
        assert built.nbytes == 16 + 24 + 8

    def test_a_mesh_without_variables_is_zero(self):
        """The topology is not data."""
        assert MeshDataset.from_arrays(**SQUARE).nbytes == 0


class TestDimensionNamesAndSizes:
    """The dimensions are the ones the data variables span."""

    def test_the_fixture_dimensions(self):
        """The names are sorted, and the sizes follow the same order."""
        mesh = MeshDataset.read_file(MESH)
        assert mesh.dimension_names == ["mesh2d_nEdges", "mesh2d_nNodes"]
        assert list(mesh.dimension_sizes.items()) == [
            ("mesh2d_nEdges", 17270),
            ("mesh2d_nNodes", 8916),
        ]

    def test_a_constructed_mesh_reports_its_own(self, built):
        """A mesh built from arrays answers as a read one does."""
        assert built.dimension_names == ["mesh2d_nFaces", "mesh2d_nNodes", "time"]
        assert built.dimension_sizes == {
            "mesh2d_nFaces": 2,
            "mesh2d_nNodes": 4,
            "time": 3,
        }

    def test_a_mesh_without_variables_has_none(self):
        """`None` for the names, as on `NetCDFBase`, and an empty mapping for the sizes."""
        mesh = MeshDataset.from_arrays(**SQUARE)
        assert mesh.dimension_names is None
        assert mesh.dimension_sizes == {}

    def test_a_selection_drops_the_axis_it_collapsed(self, built):
        """Taking one step leaves no time dimension behind."""
        assert built.selection.isel(time=0).dimension_names == [
            "mesh2d_nFaces",
            "mesh2d_nNodes",
        ]

    def test_an_unnamed_variable_is_still_counted(self, built):
        """A driver may build a variable without naming its axes."""
        built["depth"].dimensions = ()
        assert built.dimension_sizes["time"] == 3

    def test_two_lengths_for_one_dimension_are_refused(self):
        """Reporting either length would be wrong for the other variable."""
        mesh = MeshDataset.from_arrays(
            **SQUARE, data={"a": np.zeros((3, 2)), "b": np.zeros((5, 2))}
        )
        with pytest.raises(ValueError, match=r"'time'.*3.*5"):
            _ = mesh.dimension_sizes


class TestGetDimensionValues:
    """A dimension's stored coordinate, or `None` when it has none."""

    def test_a_time_axis_answers_the_raw_offsets(self, dated):
        """The numbers on disk rather than the decoded dates `time_stamp` gives."""
        assert dated.get_dimension_values("time").tolist() == [0.0, 6.0, 12.0]

    def test_a_selection_answers_the_steps_it_kept(self, dated):
        """The values describe this mesh, not the file it came from."""
        kept = dated.selection.isel(time=slice(1, 3))
        assert kept.get_dimension_values("time").tolist() == [6.0, 12.0]

    @pytest.mark.parametrize(
        "labels, expected",
        [
            ([1, 1, 2], [1, 2]),
            (["wet", "wet", "dry"], ["wet", "dry"]),
            (["2020-wet", "2020-wet", "2020-dry"], ["2020-wet", "2020-dry"]),
        ],
        ids=["numbers", "text", "text-after-a-year"],
    )
    def test_group_labels_are_not_read_as_dates(self, dated, labels, expected):
        """A grouped reduce puts labels on the axis, so the file's units stop applying.

        Args:
            labels: One group label per step.
            expected: The label of each resulting step.
        """
        grouped = dated.selection.reduce("mean", groupby=labels)
        assert grouped.get_dimension_values("time").tolist() == expected
        assert TIME_UNITS_ATTR not in grouped["depth"].attributes

    def test_writing_text_labels_warns_that_they_are_lost(self, dated, tmp_path):
        """A file has nowhere to put a season name, and saying nothing would hide it."""
        seasons = dated.selection.reduce("mean", groupby=["DJF", "DJF", "MAM"])
        with pytest.warns(UserWarning, match="could not write the time coordinate"):
            seasons.io.to_file(tmp_path / "seasons.nc")

    def test_groups_of_dates_stay_dated(self, dated):
        """An offset alias labels each group with a date, which still encodes."""
        grouped = dated.selection.reduce("mean", groupby="12h")
        assert grouped.get_dimension_values("time").tolist() == [0.0, 12.0]

    def test_assigned_numbers_replace_the_dates(self, dated):
        """`assign_coords` takes numbers, and they are not instants in the file's units."""
        assigned = dated.selection.assign_coords(time=[1, 2, 3])
        assert assigned.get_dimension_values("time").tolist() == [1.0, 2.0, 3.0]

    def test_a_shifted_axis_keeps_its_dates_in_the_file(self, dated, tmp_path):
        """Correcting the axis by a day has to survive a write, as the reader's own stamps do."""
        shifted = np.asarray(dated.time_stamp) + np.timedelta64(1, "D")
        moved = dated.selection.assign_coords(time=shifted)
        assert moved.get_dimension_values("time").tolist() == [24.0, 30.0, 36.0]
        path = tmp_path / "shifted.nc"
        moved.io.to_file(path)
        assert MeshDataset.read_file(path).time_stamp == list(shifted)

    @pytest.mark.parametrize(
        "labels",
        [
            ["2020-01", "2020-01", "2020-02"],
            list(pd.PeriodIndex(["2020-01", "2020-01", "2020-02"], freq="M")),
            [pd.Timestamp("2020-01-01")] * 2 + [pd.Timestamp("2020-02-01")],
        ],
        ids=["iso-text", "periods", "timestamps"],
    )
    def test_labels_that_are_dates_stay_dates_in_the_file(
        self, dated, labels, tmp_path
    ):
        """A month label is a date however it is spelled, and is stored as one.

        Args:
            labels: One group label per step.
            tmp_path: Where the grouped mesh is written.
        """
        path = tmp_path / "monthly.nc"
        dated.selection.reduce("mean", groupby=labels).io.to_file(path)
        months = [str(stamp)[:7] for stamp in MeshDataset.read_file(path).time_stamp]
        assert months == ["2020-01", "2020-02"]

    def test_a_stamp_that_does_not_encode_is_returned_as_it_is(self, dated):
        """A read-only accessor does not raise over one bad stamp."""
        dated["depth"].attributes["time_values"] = ["a", "b", "c"]
        assert dated.get_dimension_values("time").tolist() == ["a", "b", "c"]

    def test_stamps_without_units_come_back_as_they_are(self, built):
        """There is nothing to encode them against."""
        built["depth"].attributes["time_values"] = [10, 20, 30]
        assert built.get_dimension_values("time").tolist() == [10, 20, 30]

    @pytest.mark.parametrize("name", ["time", "mesh2d_nFaces", "nope"])
    def test_a_dimension_without_a_coordinate_answers_none(self, built, name):
        """An undated time axis, the element axis, and a name the mesh does not have.

        Args:
            name: The dimension asked for.
        """
        assert built.get_dimension_values(name) is None

    def test_a_layer_axis_answers_the_files_coordinate(self, layered):
        """The CF vertical coordinate, for the variable on the layer centres."""
        assert layered.get_dimension_values("layer").tolist() == [-0.75, -0.25]

    def test_the_interfaces_do_not_borrow_the_centres(self, layered):
        """Three interfaces cannot be labelled with two centres."""
        assert layered.get_dimension_values("interface") is None

    @pytest.mark.parametrize("degree", [1, 2])
    def test_a_fit_keeps_the_layers_apart_from_its_coefficients(self, degree):
        """The layers keep their coordinate, and the coefficients never borrow it.

        Args:
            degree: The polynomial degree; 2 gives as many coefficients as there are layers.

        Test scenario:
            The fit puts a `coefficient` axis where time was, in front of the layer axis, and the
            first axis that is neither time nor elements used to be read as the layers.
        """
        mesh = MeshDataset.from_arrays(
            **SQUARE, data={"salt": np.random.default_rng(0).random((4, 3, 2))}
        )
        mesh["salt"].dimensions = ("time", "layer", "mesh2d_nFaces")
        mesh._layer_coordinate = LayerCoordinate(values=np.array([-0.8, -0.5, -0.2]))
        fitted = mesh.selection.polyfit(degree)
        assert fitted.get_dimension_values("coefficient") is None
        assert fitted.get_dimension_values("layer").tolist() == [-0.8, -0.5, -0.2]
        assert fitted.n_layer == 3
        bottom = fitted.selection.isel_layer(0)
        assert bottom["salt"].dimensions == ("coefficient", "mesh2d_nFaces")
        slope = bottom.selection.isel_layer(0)
        assert slope["salt"].dimensions == ("mesh2d_nFaces",)

    def test_an_unlayered_fit_is_still_addressable(self, built):
        """With no layers to confuse it with, the fit axis can be tabulated and picked from."""
        fitted = built.selection.polyfit(1)
        frame = fitted.interop.to_dataframe()
        assert len(frame) >= 4
        slope = fitted.selection.isel_layer(0)["depth"]
        assert slope.dimensions == ("mesh2d_nFaces",)
        assert np.allclose(slope.data, 2.0)

    def test_an_unlayered_fit_does_not_borrow_the_layer_coordinate(self, built):
        """Two coefficients and two layer centres have nothing to do with each other."""
        built._layer_coordinate = LayerCoordinate(values=np.array([-0.75, -0.25]))
        assert built.selection.polyfit(1).get_dimension_values("coefficient") is None

    def test_labels_on_the_variable_come_first(self, layered):
        """`layer_values` wins over the file's coordinate, as it does in `sel_layer`."""
        layered["salt"].attributes["layer_values"] = [1.0, 2.0]
        assert layered.get_dimension_values("layer").tolist() == [1.0, 2.0]


class TestRefreshMetadata:
    """`refresh_metadata` picks up what changed in the file."""

    def test_an_edited_attribute_is_picked_up(self, built, tmp_path):
        """The file is rewritten under an open mesh, and the mesh reports the new attribute."""
        path = tmp_path / "mesh.nc"
        built.io.to_file(path)
        mesh = MeshDataset.read_file(path)
        built.set_global_attribute("title", "second run").io.to_file(path)
        assert "title" not in mesh.metadata.global_attributes
        assert mesh.refresh_metadata().global_attributes["title"] == "second run"
        assert mesh.global_attributes["title"] == "second run"

    def test_the_crs_of_a_reprojected_mesh_is_kept(self):
        """The file still holds the old CRS; the coordinates in memory do not."""
        source = MeshDataset.read_file(MESH)
        source.spatial.set_crs(epsg=28992)
        mesh = source.spatial.to_crs(4326)
        topology = mesh.refresh_metadata().mesh_topologies[0]
        assert mesh.epsg == 4326
        assert topology.crs_wkt == mesh.crs_wkt

    @pytest.mark.parametrize("recorded", [True, False], ids=["topology", "no-topology"])
    def test_the_reader_gets_the_options_and_the_recorded_name(
        self, recorded, monkeypatch
    ):
        """A driver-read file needs its options again, and may have recorded no mesh name.

        Args:
            recorded: Whether the mesh carries a topology record.
            monkeypatch: Replaces the reader.
        """
        mesh = MeshDataset.read_file(MESH)
        if not recorded:
            mesh._topology_info = None
        seen = {}

        def reader(cls, path, mesh_name=None, **options):
            seen.update(options, path=path, mesh_name=mesh_name)
            return mesh

        monkeypatch.setattr(MeshDataset, "read_file", classmethod(reader))
        mesh.refresh_metadata({"driver": "selafin"})
        assert seen == {
            "driver": "selafin",
            "path": mesh.file_name,
            "mesh_name": "mesh2d" if recorded else None,
        }

    def test_a_mesh_built_in_memory_is_refused(self, built):
        """There is no file to read again."""
        with pytest.raises(ValueError, match="built in memory"):
            built.refresh_metadata()
