"""A mesh file may store its elements on any axis; in memory they are always last (#2146).

D-Flow FM writes a layered result as `(time, face, layer)`. The rest of the package reads a variable as
`(time, layer, element)`, so on such a file `isel_layer` took a face for a layer, `crop` failed and
`to_file` wrote wrong values without an error.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.interop_xarray import _chunks_in_file
from pyramids.netcdf.ugrid.io import element_dimensions
from pyramids.netcdf.ugrid.models import (
    TIME_CALENDAR_ATTR,
    TIME_UNITS_ATTR,
    MeshVariable,
    order_from_names,
    standard_axis_order,
)
from tests.netcdf.ugrid.conftest import (
    FACES_LAST,
    layered_values,
    write_layered_file,
)

pytestmark = pytest.mark.core

_ORDERS = [
    FACES_LAST,
    ("time", "face", "layer"),
    ("face", "layer", "time"),
    ("face", "time", "layer"),
    ("layer", "face", "time"),
    ("layer", "time", "face"),
]
_WET = np.arange(24).reshape(4, 6) % 5 > 1


@pytest.fixture
def read(tmp_path):
    """Reads back a file whose `sal` is stored along the given order."""

    def build(order, **options):
        path = tmp_path / f"{'_'.join(order)}.nc"
        write_layered_file(path, order, **options)
        return MeshDataset.read_file(path)

    return build


class TestReadFile:
    @pytest.mark.parametrize("layers, steps", [(3, 2), (6, 6)])
    @pytest.mark.parametrize("order", _ORDERS)
    def test_the_elements_come_last(self, read, order, layers, steps):
        """Also with as many layers and steps as faces, where the sizes cannot tell the axes apart."""
        mesh = read(order, layers=layers, steps=steps)
        var = mesh["sal"]

        assert (var.shape, var.dimensions) == (
            (steps, layers, 6),
            ("time", "nmesh2d_layer", "nmesh2d_face"),
        )
        assert var._data is None, "reading the file must not load the values"
        np.testing.assert_array_equal(var.data, layered_values(steps, layers))
        assert mesh.n_layer == layers

    @pytest.mark.parametrize("order", _ORDERS)
    def test_some_steps_are_read_without_the_others(self, read, order, monkeypatch):
        """The window is cut along time wherever the file keeps it, and nothing else is loaded."""
        var = read(order, steps=4)["sal"]
        monkeypatch.setattr(var, "_loader", lambda: pytest.fail("read every step"))

        np.testing.assert_array_equal(
            var.isel(time=slice(1, 3)).data, layered_values(4, 3)[1:3]
        )

    @pytest.mark.parametrize("face_dim", ["nmesh2d_face", "cells"])
    def test_a_mesh_without_face_centres(self, read, face_dim):
        """The face-node table then says which dimension holds the faces."""
        order = ("time", "face", "layer")
        mesh = read(order, layers=6, centres=None, face_dim=face_dim)
        np.testing.assert_array_equal(mesh["sal"].data, layered_values(2, 6))

    @pytest.mark.parametrize("time_dim", ["time", "nt"])
    @pytest.mark.parametrize("order", _ORDERS[:2])
    def test_a_mesh_that_moves(self, read, order, time_dim):
        """Its face centres have a time axis as well, whatever its name, and that is not the faces."""
        mesh = read(order, steps=4, time_dim=time_dim, centres=("time", "face"))
        np.testing.assert_array_equal(mesh["sal"].data, layered_values(4, 3))

    @pytest.mark.parametrize("centres", [("face",), None])
    @pytest.mark.parametrize("face_dim", ["T", "timeface"])
    def test_a_face_dimension_with_a_name_like_time(self, read, face_dim, centres):
        mesh = read(FACES_LAST, face_dim=face_dim, centres=centres)
        assert mesh.n_face == 6
        assert mesh.mesh.face_node_connectivity.data[0].tolist() == [0, 1, 5, 4]
        assert mesh.layer_coordinate is None, "the bed level is not a layer coordinate"

    def test_a_declared_dimension_that_the_file_does_not_have(self, read):
        """Renaming a dimension with xarray or ncrename leaves `face_dimension` as it was."""
        mesh = read(_ORDERS[1], topology={"face_dimension": "old_name"})
        np.testing.assert_array_equal(mesh["sal"].data, layered_values(2, 3))
        assert mesh.layer_coordinate is None, "the bed level is not a layer coordinate"

    @pytest.mark.parametrize("centres", [("face",), None])
    def test_a_table_with_the_faces_second(self, read, centres):
        """UGRID allows it, and `face_dimension` says so when there are no face centres."""
        usual = read(FACES_LAST)
        mesh = read(
            _ORDERS[1],
            centres=centres,
            table=("corner", "face"),
            topology={} if centres else {"face_dimension": "nmesh2d_face"},
        )
        table, expected = (m.mesh.face_node_connectivity.data for m in (mesh, usual))
        np.testing.assert_array_equal(table, expected)
        np.testing.assert_array_equal(mesh["sal"].data, layered_values(2, 3))

    def test_a_table_with_the_faces_second_and_no_topology_variable(self, read):
        """A 1-D variable on the faces then says which dimension holds them."""
        mesh = read(_ORDERS[1], central=False, centres=None, table=("corner", "face"))
        assert mesh.mesh.face_node_connectivity.data[0].tolist() == [0, 1, 5, 4]
        np.testing.assert_array_equal(mesh["sal"].data, layered_values(2, 3))

    def test_a_mean_over_time_has_no_steps_to_mask(self, read):
        """With as many layers as steps the mask of the steps used to stay."""
        mean = read(FACES_LAST, steps=4, layers=4, mask=_WET).analysis.mean()
        assert mean["sal"].active is None
        np.testing.assert_array_equal(
            mean.analysis.masked_values("sal"), layered_values(4, 4).mean(axis=0)
        )

    @pytest.mark.parametrize("order", _ORDERS)
    def test_the_mask_turns_with_the_values(self, read, order, tmp_path):
        mesh = read(order, steps=4, mask=_WET)
        np.testing.assert_array_equal(mesh["sal"].active, _WET)
        np.testing.assert_array_equal(
            np.isnan(mesh.analysis.masked_values("sal"))[:, 0], ~_WET
        )
        step = mesh.selection.isel(time=1)["sal"]
        np.testing.assert_array_equal(step.active, _WET[1])
        mesh.io.to_file(tmp_path / "out.nc")
        back = MeshDataset.read_file(tmp_path / "out.nc")["sal"]
        np.testing.assert_array_equal(back.active, _WET)

    @pytest.mark.parametrize("name", ["nmesh2d_face", "cells"])
    def test_a_variable_built_with_the_names_of_the_file(self, read, tmp_path, name):
        """With as many layers as faces only the name says which axis is which, also a new one."""
        mesh = read(FACES_LAST, layers=6)
        if name != "nmesh2d_face":
            mesh = mesh.selection.rename_dims(nmesh2d_face=name)
        names = ("time", name, "nmesh2d_layer")
        values = layered_values(2, 6).transpose(0, 2, 1)
        mesh = mesh.variables.with_variable("new", values, location="face")
        mesh["new"].dimensions = names
        np.testing.assert_array_equal(
            mesh.selection.isel_layer(0)["new"].data, values[:, :, 0]
        )
        mesh.io.to_file(tmp_path / "out.nc")
        back = MeshDataset.read_file(tmp_path / "out.nc")["new"]
        np.testing.assert_array_equal(back.data, layered_values(2, 6))

    @pytest.mark.parametrize(
        "call",
        [
            lambda m: m.selection.isel_layer(1),
            lambda m: m.selection.isel(element=[0, 4]),
            lambda m: m.spatial.crop(bbox=(0.0, 0.0, 2.0, 2.0)),
            lambda m: m.analysis.to_location("node", "sal"),
            lambda m: m.analysis.fill_na_spatial("sal"),
            lambda m: m.analysis.mean(),
        ],
        ids=["isel_layer", "isel", "crop", "to_location", "fill_na_spatial", "mean"],
    )
    @pytest.mark.parametrize("order", _ORDERS[1:3])
    def test_an_operation_does_not_depend_on_the_order(self, read, order, call):
        expected, actual = call(read(FACES_LAST))["sal"], call(read(order))["sal"]
        assert actual.dimensions == expected.dimensions
        np.testing.assert_array_equal(actual.data, expected.data)


class TestToFile:
    @pytest.mark.parametrize("order", _ORDERS)
    def test_a_file_survives_the_round_trip(self, read, order, tmp_path):
        """`(time, face, layer)` used to come back as `(time, face, face)`."""
        read(order).io.to_file(tmp_path / "out.nc")
        back = MeshDataset.read_file(tmp_path / "out.nc")["sal"]
        np.testing.assert_array_equal(back.data, layered_values(2, 3))

    @pytest.fixture
    def two_faces(self):
        """A mesh of two faces that carries one variable, `s`."""

        def build(values, dimensions, active=None):
            base = MeshDataset.from_arrays(
                node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            )
            var = MeshVariable(
                name="s",
                location="face",
                mesh_name="mesh2d",
                shape=values.shape,
                dimensions=dimensions,
                active=active,
                _data=values,
            )
            return MeshDataset(base.mesh, {"s": var}, {})

        return build

    @pytest.mark.parametrize(
        "steps, face_dim",
        [(3, "mesh2d_nFaces"), (2, "mesh2d_nFaces"), (2, "cells")],
    )
    def test_a_variable_built_with_the_elements_first(
        self, two_faces, tmp_path, steps, face_dim
    ):
        """Its mask is `(time, face)` all the same. With two steps the names decide."""
        values = np.arange(2.0 * steps).reshape(2, steps)
        wet = np.arange(2 * steps).reshape(steps, 2) % 3 == 0
        mesh = two_faces(values, (face_dim, "time"), wet)
        mesh.io.to_file(tmp_path / "out.nc")

        back = MeshDataset.read_file(tmp_path / "out.nc")["s"]
        assert back.dimensions == ("time", "mesh2d_nFaces")
        np.testing.assert_array_equal(back.data, values.T)
        np.testing.assert_array_equal(back.active, wet)

    @pytest.mark.parametrize("name", ["mesh2d_nEdges", "nmesh2d_edge"])
    def test_an_edge_variable_of_a_mesh_without_an_edge_table(self, tmp_path, name):
        """The number of edges is not known then. They are not on the axis that is named as time."""
        values = np.arange(10.0).reshape(5, 2)
        mesh = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"q": values},
            data_locations={"q": "edge"},
        )
        mesh["q"].dimensions = (name, "time")
        mesh.io.to_file(tmp_path / "out.nc")
        back = MeshDataset.read_file(tmp_path / "out.nc")["q"]
        np.testing.assert_array_equal(back.data, values.T)

    @pytest.mark.parametrize(
        "shape, dimensions",
        [
            ((3,), ()),
            ((1,), ()),
            ((3, 1), ()),
            ((2, 3), ()),
            ((2, 3), ("time", "mesh2d_nFaces")),
            ((2, 3), ("time", "cells")),
            ((4, 2, 3), ()),
            ((2, 3), ("nLayers", "mesh2d_nFaces")),
        ],
    )
    def test_sizes_and_names_that_disagree_are_refused(
        self, two_faces, tmp_path, shape, dimensions
    ):
        """GDAL fills too few values up with 9.97e36, and names no variable when it has too many."""
        mesh = two_faces(np.zeros(shape), dimensions)
        with pytest.raises(ValueError, match="'s' .*the 2 faces of the mesh where"):
            mesh.io.to_file(tmp_path / "out.nc")
        assert not (tmp_path / "out.nc").exists()


@pytest.mark.interop
class TestFromXarray:
    @pytest.mark.parametrize("order", _ORDERS)
    def test_the_elements_come_last(self, read, order):
        mesh = read(FACES_LAST, layers=6)
        names = {"time": "time", "layer": "nLayers", "face": "mesh2d_nFaces"}
        mesh["sal"].dimensions = tuple(names[axis] for axis in FACES_LAST)
        exported = mesh.interop.to_xarray()
        exported["sal"] = exported["sal"].transpose(*(names[axis] for axis in order))

        var = MeshDataset.from_xarray(exported)["sal"]
        assert var.dimensions == ("time", "nLayers", "mesh2d_nFaces")
        np.testing.assert_array_equal(var.data, layered_values(2, 6))

    def test_everything_that_is_turned(self, read):
        """`transpose` turns the mask and the table too, and leaves `face_dimension` as it was."""
        mesh = read(FACES_LAST, steps=4, mask=_WET)
        mesh["sal"].dimensions = ("time", "nLayers", "mesh2d_nFaces")
        exported = mesh.interop.to_xarray()
        exported["mesh2d"].attrs["face_dimension"] = "old_name"
        turned = exported.rename_dims(mesh2d_nFaces="cells").transpose(
            ..., "cells", "time"
        )

        back = MeshDataset.from_xarray(turned)
        assert "cells" in back._own_dimensions("face"), "the name is kept for later"
        np.testing.assert_array_equal(back["sal"].data, layered_values(4, 3))
        np.testing.assert_array_equal(back["sal"].active, _WET)
        np.testing.assert_array_equal(
            back.mesh.face_node_connectivity.data, mesh.mesh.face_node_connectivity.data
        )


class TestAVariableWithTimeLast:
    """Built by hand, with the names that say so."""

    @pytest.fixture
    def mesh(self):
        mesh = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={"depth": np.arange(8.0).reshape(2, 4)},
        )
        mesh["depth"].dimensions = ("mesh2d_nFaces", "time")
        return mesh

    @pytest.mark.parametrize("wet_axes", ["documented", "as the values"])
    def test_steps_are_cut_along_time(self, mesh, wet_axes):
        """Its mask is cut with it, whichever of the two layouts it has."""
        wet = np.arange(8).reshape(4, 2) % 3 == 0
        mesh["depth"].active = wet if wet_axes == "documented" else wet.T

        cut = mesh["depth"].isel(time=slice(1, 3))
        assert cut.data.tolist() == [[1.0, 2.0], [5.0, 6.0]]
        np.testing.assert_array_equal(cut.active, wet[1:3])
        np.testing.assert_array_equal(mesh["depth"].isel(time=1).active, wet[1])
        np.testing.assert_array_equal(
            mesh["depth"].with_data(np.ones((2, 4))).active, wet
        )

    def test_every_member_turns_the_mask(self, mesh):
        """27 February to 1 March 2020: a calendar without leap days leaves out the third step."""
        wet = np.arange(8).reshape(4, 2) % 3 == 0
        mesh["depth"].active = wet.T
        mesh["depth"].attributes = {
            "time_values": list(np.arange("2020-02-27", "2020-03-02", dtype="M8[D]")),
            TIME_UNITS_ATTR: "days since 2020-01-01",
            TIME_CALENDAR_ATTR: "standard",
        }
        kept = mesh.selection.convert_calendar("noleap")["depth"].active
        np.testing.assert_array_equal(kept, wet[[0, 1, 3]])
        np.testing.assert_array_equal(mesh.topology.active_mask("depth"), wet)
        later = mesh.selection.shift(1)["depth"].active
        np.testing.assert_array_equal(later[1:], wet[:-1])

    def test_a_table_takes_the_first_step(self, mesh):
        table = mesh.vector.to_geodataframe("depth")
        assert table["depth"].tolist() == [0.0, 4.0]


class TestALayeredVariableBuiltByHand:
    @pytest.mark.parametrize("order", _ORDERS)
    def test_its_mask_is_kept(self, read, order, tmp_path):
        """The mask is `(time, face)` whatever the order of the values is."""
        mesh = read(FACES_LAST, steps=4)
        turned = [FACES_LAST.index(axis) for axis in order]
        names = tuple(mesh["sal"].dimensions[axis] for axis in turned)
        values = layered_values(4, 3).transpose(turned)
        mesh = mesh.variables.with_variable("new", values, location="face")
        mesh["new"].dimensions, mesh["new"].active = names, _WET

        dry = np.isnan(mesh.analysis.masked_values("new"))
        np.testing.assert_array_equal(
            dry.transpose(np.argsort(turned)), np.repeat(~_WET[:, None], 3, axis=1)
        )
        for kept in (
            mesh.selection.isel_layer(0),
            mesh.selection.isel_layer([0, 2]),
            mesh.analysis.clip(0.0, 9.0, "new"),
        ):
            np.testing.assert_array_equal(kept["new"].active, _WET)
        mesh.io.to_file(tmp_path / "out.nc")
        back = MeshDataset.read_file(tmp_path / "out.nc")["new"]
        np.testing.assert_array_equal(back.active, _WET)
        np.testing.assert_array_equal(back.data, layered_values(4, 3))


class TestElementDimensions:
    @pytest.mark.parametrize(
        "topology, coordinates, table, expected",
        [
            ({}, ["x"], "table", "cells"),
            ({}, [None, "", "gone"], "table", "cells"),
            ({}, [None], "turned", "corners"),
            ({}, ["x"], "turned", "cells"),
            ({}, ["moving"], "table", "cells"),
            ({}, ["steps second"], "table", "cells"),
            ({}, ["moving"], None, "cells"),
            ({}, ["stored first"], None, "cells"),
            ({}, ["T"], None, "T"),
            ({"face_dimension": "declared"}, ["x"], "table", "declared"),
            ({"face_dimension": "not in the file"}, ["x"], "table", "cells"),
            ({"edge_dimension": "declared"}, ["gone"], "gone", None),
        ],
    )
    def test_the_topology_says_which_one_it_is(
        self, topology, coordinates, table, expected
    ):
        arrays = {
            "x": ["cells"],
            "moving": ["nt", "cells"],
            "steps second": ["cells", "nt"],
            "stored first": ["cells", "time"],
            "T": ["T"],
            "table": ["cells", "corners"],
            "turned": ["corners", "cells"],
        }
        found = element_dimensions(
            topology,
            {"face": (coordinates, table)},
            lambda name: arrays.get(name, []),
            {"cells", "corners", "time", "nt", "T", "declared"},
        )
        assert found == ({"face": expected} if expected else {})


class TestStandardAxisOrder:
    @pytest.mark.parametrize(
        "rank, element, time, expected",
        [
            (1, 0, None, None),
            (3, 2, 0, None),
            (3, 2, None, None),
            (3, 2, 1, (1, 0, 2)),
            (2, 0, 1, (1, 0)),
            (3, 1, 0, (0, 2, 1)),
            (3, 0, 2, (2, 1, 0)),
            (4, 1, None, (0, 2, 3, 1)),
            (2, 0, 0, (1, 0)),
        ],
    )
    def test_time_first_and_the_others_as_stored(self, rank, element, time, expected):
        assert standard_axis_order(rank, element, time) == expected

    @pytest.mark.parametrize("element_dimension", ["cells", None])
    def test_names_that_do_not_say_where_the_elements_are(self, element_dimension):
        assert order_from_names(("time", "faces", "layer"), element_dimension) is None


class TestChunksInFile:
    @pytest.mark.parametrize(
        "chunks, order, expected",
        [
            ("auto", (0, 2, 1), "auto"),
            (5, (0, 2, 1), 5),
            ((1, 2, 3), None, (1, 2, 3)),
            ((1, 2, 3), (0, 2, 1), (1, 3, 2)),
            ([1, 2, 3], (2, 1, 0), (3, 2, 1)),
            ({0: 1, 1: 2}, (0, 2, 1), {0: 1, 2: 2}),
            ({"bands": 4}, (0, 2, 1), {"bands": 4}),
        ],
    )
    def test_a_size_per_axis_follows_the_axis(self, chunks, order, expected):
        assert _chunks_in_file(chunks, order) == expected
