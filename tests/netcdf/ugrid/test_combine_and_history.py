"""`combine`, `coords` and `cf_history` on a mesh (#1885).

The three `NetCDFBase` members a mesh had no equivalent for: arithmetic between two meshes that
respects their gaps, the dimension coordinates as one mapping, and the record of what was done.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from pyramids.base._errors import AlignmentError
from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

NODE_X = np.array([0.0, 1.0, 1.0, 0.0])
NODE_Y = np.array([0.0, 0.0, 1.0, 1.0])
FACES = np.array([[0, 1, 2], [0, 2, 3]])
EXTERNAL = "2020-01-01T00:00:00Z: model run"


def _mesh(values, *, nodata=-999.0, node_x=NODE_X, name="depth"):
    """Two triangles carrying one variable."""
    mesh = MeshDataset.from_arrays(
        node_x=node_x,
        node_y=NODE_Y,
        face_node_connectivity=FACES,
        data={name: np.asarray(values)},
        data_locations={name: "face"},
    )
    mesh[name].nodata = nodata
    return mesh


def _on_edges():
    """Two values said to sit on edges, so that only the location differs from `_mesh`."""
    mesh = _mesh([1.0, 1.0])
    mesh["depth"].location = "edge"
    return mesh


def _daily(n_steps=6):
    """A dated mesh with a history, long enough for every recorded operation."""
    mesh = _mesh(np.arange(2.0 * n_steps).reshape(n_steps, 2) + 1.0)
    days = np.arange(n_steps).astype("timedelta64[D]")
    mesh["depth"].attributes = {
        "time_values": list(np.datetime64("2020-01-01", "ns") + days),
        "time_units": "days since 2020-01-01",
        "calendar": "standard",
    }
    return mesh.set_global_attribute("history", EXTERNAL)


def _steps(mesh) -> list[str]:
    """The recorded step names of a mesh, without their timestamps."""
    return [line.split(": ", 1)[1] for line in mesh.cf_history.splitlines()]


class TestCombine:
    """`mesh.analysis.combine` works on the elements that hold data in both meshes."""

    @pytest.mark.parametrize("swapped, expected", [(False, 3.0), (True, -3.0)])
    def test_a_gap_in_either_mesh_is_a_gap(self, swapped, expected):
        """Subtracting the arrays gives -1002.0 on the face that is dry in one run.

        Args:
            swapped: Whether the gap is in the second operand.
            expected: The difference on the face with data in both.
        """
        pair = [_mesh([5.0, -999.0]), _mesh([2.0, 3.0], nodata=None)]
        left, right = reversed(pair) if swapped else pair

        depth = left.analysis.combine(right, np.subtract)["depth"]

        np.testing.assert_array_equal(depth.data, [expected, np.nan])
        assert np.isnan(depth.nodata)

    def test_func_sees_only_the_elements_with_data(self):
        """The sentinel never reaches `func`, so a ratio or a logarithm is safe."""
        seen = []

        def record(a, b):
            """Keep the operands and answer the first."""
            seen.append((a.tolist(), b.tolist()))
            return a

        _mesh([5.0, -999.0]).analysis.combine(_mesh([2.0, 3.0]), record)

        assert seen == [([5.0], [2.0])]

    def test_every_step_is_combined(self):
        """A temporal variable keeps its shape and this mesh's stamps."""
        mesh = _daily(3)
        change = mesh.analysis.combine(_mesh(np.ones((3, 2))), np.subtract)

        assert change["depth"].data.tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
        assert change.time_stamp == mesh.time_stamp

    @pytest.mark.parametrize("func, dtype", [(np.add, "float32"), (np.less, "float32")])
    def test_an_integer_result_can_hold_the_gap(self, func, dtype):
        """An integer or boolean answer is widened to a float, which has a `NaN`.

        Args:
            func: The operation; `less` answers booleans.
            dtype: The dtype of the combined values.
        """
        left = _mesh(np.array([5, -999], dtype="int16"), nodata=-999)
        right = _mesh(np.array([2, 3], dtype="int16"), nodata=-999)

        depth = left.analysis.combine(right, func)["depth"]

        assert depth.data.dtype == dtype
        assert np.isnan(depth.data[1])

    def test_the_operands_are_not_changed(self):
        """Neither mesh is written to, and the other variables come through."""
        left = _mesh([5.0, -999.0]).variables.with_variable(
            "bed", np.array([1.0, 2.0]), location="face"
        )
        right = _mesh([2.0, 3.0])

        result = left.analysis.combine(right, np.subtract, variable_name="depth")

        assert result["bed"].data.tolist() == [1.0, 2.0]
        assert left["depth"].data.tolist() == [5.0, -999.0]
        assert right["depth"].data.tolist() == [2.0, 3.0]

    @pytest.mark.parametrize(
        "other, error, message",
        [
            (
                _mesh([1.0, 1.0], node_x=NODE_X * 2),
                AlignmentError,
                "same mesh topology",
            ),
            (_mesh([[1.0, 1.0], [2.0, 2.0]]), ValueError, r"\(2,\).*\(2, 2\)"),
            (_on_edges(), ValueError, "faces here.*edges in the other"),
            (_mesh([1.0, 1.0], name="bed"), KeyError, "depth"),
            (
                np.array([1.0, 1.0]),
                TypeError,
                "expected another MeshDataset, got ndarray",
            ),
        ],
        ids=["topology", "shape", "location", "name", "not-a-mesh"],
    )
    def test_an_operand_that_does_not_fit_is_refused(self, other, error, message):
        """The mismatch is named rather than left to a numpy broadcasting error.

        Args:
            other: The second operand.
            error: The exception it raises.
            message: What the message has to say.
        """
        mesh = _mesh([5.0, 6.0])

        with pytest.raises(error, match=message):
            mesh.analysis.combine(other, np.subtract)

    @pytest.mark.parametrize(
        "func, error, message",
        [
            ("subtract", TypeError, "func must be callable, got str"),
            (lambda a, b: a[:1], ValueError, "one value per element"),
            (lambda a, b: float(a.sum()), ValueError, "one value per element"),
        ],
        ids=["not-callable", "short", "scalar"],
    )
    def test_a_func_that_does_not_fit_is_refused(self, func, error, message):
        """A reducer would otherwise be broadcast over every element without a word.

        Args:
            func: The faulty callable.
            error: The exception it raises.
            message: What the message has to say.
        """
        left, right = _mesh([5.0, 6.0]), _mesh([2.0, 3.0])

        with pytest.raises(error, match=message):
            left.analysis.combine(right, func)


class TestCoords:
    """`mesh.coords` gathers `get_dimension_values` over the dimensions."""

    def test_only_the_dimensions_with_a_coordinate_are_listed(self):
        """The element axis has none, so a dated mesh lists its time offsets alone."""
        coords = _daily(3).coords

        assert {name: values.tolist() for name, values in coords.items()} == {
            "time": [0.0, 1.0, 2.0]
        }

    def test_a_mesh_without_coordinates_has_an_empty_mapping(self):
        """Neither a static mesh nor one with no variables is an error."""
        mesh = _mesh([1.0, 2.0])

        assert mesh.coords == {}
        assert mesh.variables.drop_variables("depth").coords == {}

    def test_a_layer_coordinate_is_listed(self):
        """The layer axis is a dimension with a coordinate like any other."""
        mesh = _mesh(np.ones((2, 3, 2)))
        mesh["depth"].attributes = {"layer_values": [-0.9, -0.5, -0.1]}

        assert {name: values.tolist() for name, values in mesh.coords.items()} == {
            "depth_dim1": [-0.9, -0.5, -0.1]
        }


class TestCfHistory:
    """The `history` attribute gains a line per operation that changes the values."""

    #: Each recorded operation, its engine, and a call that works on `_daily()`.
    RECORDED = {
        "crop": ("spatial", (), {"bbox": (0.0, 0.0, 1.0, 1.0)}),
        "to_crs": ("spatial", (3857,), {}),
        "resample": ("spatial", ("2D",), {}),
        "reduce": ("selection", ("mean",), {}),
        "coarsen": ("selection", (2,), {}),
        "rolling": ("selection", (2,), {}),
        "rolling_exp": ("selection", (0.5,), {}),
        "diff": ("selection", (), {}),
        "cumsum": ("selection", (), {}),
        "cumprod": ("selection", (), {}),
        "shift": ("selection", (1,), {}),
        "rank": ("selection", (), {}),
        "interpolate_na": ("selection", (), {}),
        "interp": ("selection", (), {"time": [np.datetime64("2020-01-02")]}),
        "anomaly": ("selection", (), {}),
        "pad": ("selection", (), {"time": (1, 1)}),
        "bfill": ("selection", (), {}),
        "ffill": ("selection", (), {}),
        "dropna": ("selection", (), {}),
    }

    @pytest.mark.parametrize("op", sorted(RECORDED))
    def test_an_operation_adds_one_line_to_its_result(self, op):
        """The file's own text stays first, and the source mesh does not gain the line.

        Args:
            op: The operation, one of those `NetCDFBase` records.

        Test scenario:
            `spatial.resample` runs `selection.reduce` inside, so one line also shows that a
            nested step is not recorded beside the one that was called. A derivation shares its
            source's attribute mapping, which is how the source could gain the line.
        """
        engine, args, kwargs = self.RECORDED[op]
        mesh = _daily()

        result = getattr(getattr(mesh, engine), op)(*args, **kwargs)

        assert _steps(result) == ["model run", op]
        assert re.fullmatch(
            rf"\d{{4}}-\d\d-\d\dT\d\d:\d\d:\d\dZ: {op}",
            result.cf_history.splitlines()[-1],
        )
        assert mesh.cf_history == EXTERNAL

    def test_a_selection_adds_nothing_and_loses_nothing(self):
        """Choosing or renaming values does not change them, but the record stays."""
        mesh = _daily().selection.diff()

        assert _steps(mesh.selection.isel(time=0)) == ["model run", "diff"]
        assert _steps(mesh.selection.head(2)) == ["model run", "diff"]

    def test_a_line_added_in_place_stays_on_that_mesh(self):
        """A selection shares its source's attributes, which a line must not reach."""
        mesh = _daily()
        step = mesh.selection.isel(time=0)

        step._stamp_history("edited")

        assert _steps(step) == ["model run", "edited"]
        assert mesh.cf_history == EXTERNAL

    def test_the_record_is_written_and_read_back(self, tmp_path):
        """The file carries the steps, and reading it continues from them.

        Args:
            tmp_path: pytest temp directory.
        """
        path = str(tmp_path / "steps.nc")
        written = _daily().selection.diff()
        written.io.to_file(path)

        mesh = MeshDataset.read_file(path)

        assert mesh.cf_history == written.cf_history
        assert _steps(mesh.selection.reduce("mean")) == ["model run", "diff", "reduce"]

    def test_a_mesh_without_a_history(self):
        """An empty text rather than a missing attribute, and a first step starts it."""
        mesh = _mesh([[1.0, 2.0], [3.0, 4.0]])

        assert mesh.cf_history == ""
        assert _steps(mesh.selection.reduce("mean")) == ["reduce"]
        assert "history" not in mesh.global_attributes

    def test_the_same_steps_are_identical_whenever_they_ran(self):
        """The timestamps differ from run to run, which says nothing about the values."""
        first, second = _daily().selection.diff(), _daily().selection.diff()
        second = second.set_global_attribute("history", "at another time")

        assert first.analysis.identical(second)
        assert not first.analysis.identical(
            second.set_global_attribute("title", "other")
        )
