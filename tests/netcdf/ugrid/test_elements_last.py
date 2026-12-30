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
    MeshVariable,
    elements_last_order,
    order_from_names,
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
]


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
        mesh = read(order, layers=6, centres=False, face_dim=face_dim)
        np.testing.assert_array_equal(mesh["sal"].data, layered_values(2, 6))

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
        """Its mask turns with it. With as many steps as faces the names decide."""
        values = np.arange(2.0 * steps).reshape(2, steps)
        wet = values % 3 == 0
        mesh = two_faces(values, (face_dim, "time"), wet)
        mesh.io.to_file(tmp_path / "out.nc")

        back = MeshDataset.read_file(tmp_path / "out.nc")["s"]
        assert back.dimensions == ("time", "mesh2d_nFaces")
        np.testing.assert_array_equal(back.data, values.T)
        np.testing.assert_array_equal(back.active, wet.T)

    @pytest.mark.parametrize(
        "shape, dimensions",
        [
            ((3,), ()),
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
        """GDAL leaves values out, or writes what is in memory after them."""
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


class TestElementDimensions:
    @pytest.mark.parametrize(
        "topology, names, expected",
        [
            ({}, ["x", "table"], {"face": "cells"}),
            ({}, [None, "", "gone", "table"], {"face": "rows"}),
            ({"face_dimension": "declared"}, ["x"], {"face": "declared"}),
            ({"edge_dimension": "declared"}, ["gone"], {}),
        ],
    )
    def test_the_topology_says_which_one_it_is(self, topology, names, expected):
        arrays = {"x": ["cells"], "table": ["rows", "corners"]}
        found = element_dimensions(
            topology, {"face": names}, lambda name: arrays.get(name, [])
        )
        assert found == expected


class TestElementsLastOrder:
    @pytest.mark.parametrize(
        "rank, element, time, expected",
        [
            (1, 0, None, None),
            (3, 2, 1, None),
            (2, 0, 1, (1, 0)),
            (3, 1, 0, (0, 2, 1)),
            (3, 0, 2, (2, 1, 0)),
            (4, 1, None, (0, 2, 3, 1)),
            (2, 0, 0, (1, 0)),
        ],
    )
    def test_time_first_and_the_others_as_stored(self, rank, element, time, expected):
        assert elements_last_order(rank, element, time) == expected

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
