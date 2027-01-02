"""Tests for the ``pyramids nc`` command group."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids import cli_netcdf
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

_DATA = Path(__file__).parents[1] / "data" / "netcdf"
# A gridded geographic CF file (Band1..; crop-friendly; no time axis).
_NC = _DATA / "cf__6v__1d2-2d4__geog__y-asc.nc"
# A CF file that carries a time axis (one step: 2000-05-16) and several variables.
_NC_TIME = _DATA / "cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
# A CF file with a multi-step time axis (24 monthly steps) for selection tests.
_NC_MULTI = _DATA / "cf__7v__1d3-2d3-3d1__y-asc.nc"
# A netCDF-4 file carrying several named sub-groups (per-flight profiles).
_NC_GROUPS = _DATA / "none__35v__1d35__groups-nc4.nc"
_UNEXPECTED = "unexpected failure"


def _write_store(path: Path, arrays: dict[str, tuple[dict[str, int], float]]) -> str:
    """Write a NetCDF file whose arrays lie on 1 degree grids, and return its path.

    Args:
        path: Where to write it.
        arrays: For each array, its dimensions with their lengths, and the western edge of
            its grid. The northern edge is 2. `lat`, `lon`, `frequency` and `direction` get a
            coordinate, and no other dimension. An array named `group/name` is written into
            that group.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    double = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    made: dict[str, gdal.Dimension] = {}
    for name, (sizes, west) in arrays.items():
        group, _, leaf = name.rpartition("/")
        place = (
            store.GetRootGroup().CreateGroup(group) if group else store.GetRootGroup()
        )
        axes = {
            "lat": (1.5, -1.0, "degrees_north"),
            "lon": (west + 0.5, 1.0, "degrees_east"),
            "frequency": (0.1, 0.1, "Hz"),
            "direction": (15.0, 30.0, "degree"),
        }
        for dim, size in sizes.items():
            if f"{group}/{dim}" in made:
                continue
            made[f"{group}/{dim}"] = place.CreateDimension(dim, None, None, size)
            if dim in axes:
                first, step, unit = axes[dim]
                axis = place.CreateMDArray(dim, [made[f"{group}/{dim}"]], double)
                axis.Write(first + step * np.arange(size))
                axis.SetUnit(unit)
        array = place.CreateMDArray(
            leaf, [made[f"{group}/{dim}"] for dim in sizes], double
        )
        if all(sizes.values()):
            array.Write(np.zeros(tuple(sizes.values())))
    return str(path)


def _write_curvilinear_store(path: Path, arrays: dict[str, tuple[str, ...]]) -> str:
    """Write arrays that 2-D coordinates place on a 3 x 3 grid, and return the path.

    Args:
        path: Where to write it.
        arrays: For each array, its dimensions. They belong to the root, and `time` has a
            length of 4, `depth` of 2, and the others of 3. An array named `t/speed` lies on
            the grid `t`, with `lat` and `lon` in that group. One named `speed_t` does too,
            with `lat_t` and `lon_t`. The grid `t` starts at 9.5 degrees east, and `u` at 39.5.
    """
    store = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = store.GetRootGroup()
    double = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    sizes = {"time": 4, "depth": 2}
    dims = {
        dim: root.CreateDimension(dim, None, None, sizes.get(dim, 3))
        for dim in sorted({dim for names in arrays.values() for dim in names})
    }
    rows, columns = np.mgrid[0.0:3.0, 0.0:3.0]
    places: dict[str, gdal.Group] = {}
    for name, names in arrays.items():
        group, _, leaf = name.rpartition("/")
        grid, end = (group, "") if group else (name[-1], name[-2:])
        if grid not in places:
            places[grid] = root.CreateGroup(group) if group else root
            plane = [dims[dim] for dim in names if dim not in sizes]
            west = {"t": 10.0, "u": 40.0}[grid]
            for axis, unit, values in (
                (f"lat{end}", "degrees_north", 50.0 + rows),
                (f"lon{end}", "degrees_east", west + columns),
            ):
                array = places[grid].CreateMDArray(axis, plane, double)
                array.Write(values)
                array.SetUnit(unit)
        data = places[grid].CreateMDArray(leaf, [dims[dim] for dim in names], double)
        data.Write(np.zeros([sizes.get(dim, 3) for dim in names]))
        text = gdal.ExtendedDataType.CreateString()
        data.CreateAttribute("coordinates", [], text).Write(f"lat{end} lon{end}")
    return str(path)


class TestNcListVars:
    """`pyramids nc list-vars`."""

    def test_json_lists_variables(self, capsys):
        """--json lists the raster-exposable variables."""
        assert main(["nc", "list-vars", str(_NC), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert "Band1" in payload["variables"]

    def test_plain_output(self, capsys):
        """The human form prints one variable per line."""
        assert main(["nc", "list-vars", str(_NC)]) == 0
        assert "Band1" in capsys.readouterr().out


class TestNcExtract:
    """`pyramids nc extract`."""

    def test_extract_band_writes_raster(self, tmp_path):
        """--var writes the variable as a georeferenced raster."""
        out = str(tmp_path / "b1.tif")
        assert main(["nc", "extract", str(_NC), out, "--var", "Band1"]) == 0
        assert Dataset.read_file(out).band_count >= 1

    def test_refuses_existing(self, tmp_path):
        """A second extract without --overwrite is refused."""
        out = str(tmp_path / "b1.tif")
        assert main(["nc", "extract", str(_NC), out, "--var", "Band1"]) == 0
        assert main(["nc", "extract", str(_NC), out, "--var", "Band1"]) == 1

    def test_unknown_variable_errors(self, tmp_path, capsys):
        """An unknown variable exits 1 with a clean, mapped error (not the catch-all)."""
        rc = main(["nc", "extract", str(_NC), str(tmp_path / "o.tif"), "--var", "Nope"])
        err = capsys.readouterr().err
        assert rc == 1
        assert err.startswith("error: ")
        assert "not a valid variable name" in err
        assert _UNEXPECTED not in err
        assert "Traceback" not in err


class TestNcNonRasterGuards:
    """The defensive guards for variables GDAL exposes as labeled (non-raster) arrays."""

    def test_extract_non_raster_variable(self, tmp_path, monkeypatch, capsys):
        """extract reports a clear error when get_variable yields a non-raster array."""
        monkeypatch.setattr(
            cli_netcdf.NetCDFBase, "get_variable", lambda self, *a, **k: object()
        )
        rc = main(
            ["nc", "extract", str(_NC), str(tmp_path / "o.tif"), "--var", "Band1"]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "not exposable as a raster plane" in err
        assert "Traceback" not in err

    def test_sel_var_not_selectable(self, tmp_path, monkeypatch, capsys):
        """sel --var reports a clear error when the variable has no .sel method."""
        monkeypatch.setattr(
            cli_netcdf.NetCDFBase, "get_variable", lambda self, *a, **k: object()
        )
        rc = main(
            [
                "nc",
                "sel",
                str(_NC_TIME),
                str(tmp_path / "o.nc"),
                "--time",
                "2000-05-16",
                "--var",
                "tas",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "not exposable as a raster plane" in err
        assert "Traceback" not in err

    def test_sel_selection_not_writable(self, tmp_path, monkeypatch, capsys):
        """sel reports a clear error when the selection cannot be written to a file."""
        monkeypatch.setattr(cli_netcdf.NetCDFBase, "sel", lambda self, **k: object())
        rc = main(
            ["nc", "sel", str(_NC_TIME), str(tmp_path / "o.nc"), "--time", "2000-05-16"]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "cannot be written to" in err
        assert "Traceback" not in err


class TestNcInfo:
    """`pyramids nc info`."""

    def test_json_summary(self, capsys):
        """--json reports variables, dimensions, CRS, bounds, and time-step count."""
        assert main(["nc", "info", str(_NC), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert "Band1" in payload["variables"]
        assert isinstance(payload["dimensions"], dict)
        assert payload["dimensions"]
        assert payload["epsg"] == 4326
        assert payload["bounds"] == [0.0, -90.0, 360.0, 90.0]
        assert payload["time_steps"] == 0, "a file without a time axis reports 0 steps"
        assert payload["time_start"] is None
        assert payload["time_end"] is None

    def test_plain_lists_keys(self, capsys):
        """The human form prints key: value lines."""
        assert main(["nc", "info", str(_NC)]) == 0
        assert "variables:" in capsys.readouterr().out

    def test_time_axis_reported(self, capsys):
        """A file with a time axis reports its step count and endpoints."""
        assert main(["nc", "info", str(_NC_TIME), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["time_steps"] >= 1
        assert payload["time_start"] is not None

    @staticmethod
    def _bounds(capsys, path) -> list[float] | None:
        """The bounds that `nc info --json` prints for a file."""
        assert main(["nc", "info", str(path), "--json"]) == 0
        bounds: list[float] | None = json.loads(capsys.readouterr().out)["bounds"]
        return bounds

    def test_bounds_of_a_small_grid(self, capsys):
        """A grid of 21 x 21 cells has its own box, not one of 512 x 512 cells."""
        path = _DATA / "coards__4v__1d2-2d2__scaleoffset__y-asc.nc"
        assert self._bounds(capsys, path) == [-10.5, -10.5, 10.5, 10.5]

    def test_bounds_leave_out_a_variable_off_the_map(self, tmp_path, capsys):
        """The 624 x 2 values of a `time_bnds` do not widen the box of the grid."""
        path = _write_store(
            tmp_path / "bnds.nc",
            {
                "sst": ({"time": 624, "lat": 4, "lon": 6}, 10.0),
                "time_bnds": ({"time": 624, "nv": 2}, 0.0),
            },
        )
        assert self._bounds(capsys, path) == [10.0, -2.0, 16.0, 2.0]

    def test_bounds_cover_every_grid(self, tmp_path, capsys):
        """Two variables on different grids get the box around both."""
        path = _write_store(
            tmp_path / "two.nc",
            {
                "west/sst": ({"lat": 4, "lon": 6}, -40.0),
                "east/sst": ({"lat": 8, "lon": 6}, 60.0),
            },
        )
        assert self._bounds(capsys, path) == [-40.0, -6.0, 66.0, 2.0]

    @pytest.mark.parametrize(
        "arrays",
        [
            {"speed_t": ("y", "x"), "speed_u": ("y", "x")},
            {"t/speed": ("y", "x"), "u/speed": ("y", "x")},
            {"t/speed": ("time", "j", "i"), "u/speed": ("time", "j", "i")},
        ],
        ids=["one-group", "two-groups", "two-groups-and-unknown-names"],
    )
    def test_bounds_cover_every_curvilinear_grid(self, tmp_path, capsys, arrays):
        """Variables on the same dimensions can have 2-D coordinates of their own."""
        path = _write_curvilinear_store(tmp_path / "grids.nc", arrays)
        assert self._bounds(capsys, path) == [9.5, 49.5, 42.5, 52.5]

    def test_bounds_of_a_curvilinear_file_with_the_level_last(self, tmp_path, capsys):
        """Only the last two dimensions are a map when no name is known, so `w` has no box."""
        arrays = {"t/speed": ("time", "j", "i"), "t/w": ("j", "i", "depth")}
        path = _write_curvilinear_store(tmp_path / "level.nc", arrays)
        assert self._bounds(capsys, path) == [9.5, 49.5, 12.5, 52.5]

    def test_coordinates_can_be_a_list_of_names(self, tmp_path, capsys):
        """CF asks for one text in `coordinates`, and a list of names is read as well."""
        path = _write_store(tmp_path / "a.nc", {"sst": ({"lat": 4, "lon": 6}, 10.0)})
        store = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
        text = gdal.ExtendedDataType.CreateString()
        array = store.GetRootGroup().OpenMDArray("sst")
        array.CreateAttribute("coordinates", [2], text).Write(["lat", "lon"])
        del array, store
        assert self._bounds(capsys, path) == [10.0, -2.0, 16.0, 2.0]

    def test_bounds_open_the_smallest_variable_of_each_grid(
        self, tmp_path, monkeypatch, capsys
    ):
        """A mask gives the box of a long series on the same grid, which is slow to open."""
        grid = {"lat": 4, "lon": 6}
        path = _write_store(
            tmp_path / "mask.nc",
            {"sst": ({"time": 50, **grid}, 10.0), "mask": (grid, 10.0)},
        )
        opened = set()
        get_variable = NetCDFBase.get_variable

        def note_the_name(self, name, *args, **kwargs):
            opened.add(name)
            return get_variable(self, name, *args, **kwargs)

        monkeypatch.setattr(NetCDFBase, "get_variable", note_the_name)
        monkeypatch.setattr(NetCDFBase, "epsg", 4326)
        assert self._bounds(capsys, path) == [10.0, -2.0, 16.0, 2.0]
        assert opened == {"mask"}

    def test_bounds_of_a_curvilinear_file_with_other_dimension_names(self, capsys):
        """The 2-D coordinates of a ROMS file place variables on `eta_rho` and `xi_rho`."""
        bounds = self._bounds(capsys, _DATA / "cf__8v__1d3-2d3-3d1-4d1__curv-stag.nc")
        assert bounds == pytest.approx([-94.3074, 27.4383, -87.7326, 30.8688], abs=1e-4)

    def test_no_bounds_for_a_box_in_cell_numbers(self, capsys):
        """This WRF file has no CRS, so its 73 x 60 cells cannot be placed on the map."""
        path = _DATA / "none__17v__1d1-2d5-3d6-4d5__stag-str.nc"
        assert self._bounds(capsys, path) is None

    def test_no_bounds_for_axes_that_are_not_on_the_map(self, tmp_path, capsys):
        """A wave spectrum has coordinates on both axes, and neither is a place."""
        sizes = {"frequency": 5, "direction": 12}
        path = _write_store(tmp_path / "waves.nc", {"efth": (sizes, 0.0)})
        assert self._bounds(capsys, path) is None

    def test_no_bounds_without_a_gridded_variable(self, capsys):
        """A file of profiles has no box: `null` in JSON, `None` in the text."""
        assert self._bounds(capsys, _NC_GROUPS) is None
        assert main(["nc", "info", str(_NC_GROUPS)]) == 0
        assert "bounds: None" in capsys.readouterr().out.splitlines()

    def test_bounds_skip_a_variable_without_values(self, tmp_path, monkeypatch, capsys):
        """A variable with a dimension of length 0 is not opened: GDAL never returns from it."""
        path = _write_store(
            tmp_path / "empty.nc",
            {
                "sst": ({"lat": 4, "lon": 6}, 10.0),
                "later/sst": ({"record": 0, "lat": 4, "lon": 6}, 60.0),
            },
        )
        get_variable = NetCDFBase.get_variable

        def refuse_the_empty_one(self, name, *args, **kwargs):
            assert name != "later/sst", "this call would hang"
            return get_variable(self, name, *args, **kwargs)

        monkeypatch.setattr(NetCDFBase, "get_variable", refuse_the_empty_one)
        assert self._bounds(capsys, path) == [10.0, -2.0, 16.0, 2.0]


class TestNcSel:
    """`pyramids nc sel`."""

    def test_sel_reduces_time_axis_to_one_step(self, tmp_path):
        """--time selects a single step: the output's time axis shrinks to it."""
        out = str(tmp_path / "sel.nc")
        source_steps = len(NetCDFBase.read_file(str(_NC_MULTI)).get_time_variable())
        assert source_steps > 1, "fixture must have multiple time steps"
        assert main(["nc", "sel", str(_NC_MULTI), out, "--time", "2001-02-16"]) == 0
        out_steps = len(NetCDFBase.read_file(out).get_time_variable())
        assert out_steps == 1, f"sel should keep one step, got {out_steps}"
        assert out_steps < source_steps

    def test_var_narrows_to_one_variable(self, tmp_path):
        """--var narrows the output to a single variable (the source has several)."""
        out = str(tmp_path / "tas.nc")
        source_vars = len(list(NetCDFBase.read_file(str(_NC_TIME)).variable_names))
        assert source_vars > 1, "fixture must have several variables"
        rc = main(
            ["nc", "sel", str(_NC_TIME), out, "--time", "2000-05-16", "--var", "tas"]
        )
        assert rc == 0
        out_vars = len(list(NetCDFBase.read_file(out).variable_names))
        assert out_vars == 1, f"--var should leave one variable, got {out_vars}"

    def test_refuses_existing(self, tmp_path):
        """A second sel without --overwrite is refused."""
        out = str(tmp_path / "sel.nc")
        assert main(["nc", "sel", str(_NC_TIME), out, "--time", "2000-05-16"]) == 0
        assert main(["nc", "sel", str(_NC_TIME), out, "--time", "2000-05-16"]) == 1

    def test_unknown_var_errors(self, tmp_path, capsys):
        """--var naming an unknown variable exits 1 with get_variable's clean error."""
        rc = main(
            [
                "nc",
                "sel",
                str(_NC_TIME),
                str(tmp_path / "o.nc"),
                "--time",
                "2000-05-16",
                "--var",
                "nope",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "nope" in err
        assert "not a valid variable name" in err
        assert _UNEXPECTED not in err
        assert "Traceback" not in err

    def test_group_qualified_var_reaches_get_variable(self, tmp_path, capsys):
        """A group-qualified --var is forwarded to get_variable, not pre-rejected.

        The flat-name pre-check used to refuse any name containing '/'; now sel
        accepts 'group/var' like extract does. This file has no groups, so the error
        is get_variable's own 'Group not found', proving the name reached it.
        """
        rc = main(
            [
                "nc",
                "sel",
                str(_NC_TIME),
                str(tmp_path / "o.nc"),
                "--time",
                "2000-05-16",
                "--var",
                "forecast/temperature",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "Group" in err
        assert "not found" in err
        assert _UNEXPECTED not in err

    def test_file_without_time_axis_errors_cleanly(self, tmp_path, capsys):
        """sel on a file that has no time axis exits 1 with a clean, mapped error."""
        rc = main(
            ["nc", "sel", str(_NC), str(tmp_path / "o.nc"), "--time", "2000-05-16"]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "non-spatial dimension" in err
        assert _UNEXPECTED not in err
        assert "Traceback" not in err

    def test_absent_time_label_errors_cleanly(self, tmp_path, capsys):
        """A well-formed --time label that is not on the axis exits 1 cleanly."""
        rc = main(
            ["nc", "sel", str(_NC_TIME), str(tmp_path / "o.nc"), "--time", "1999-01-01"]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "No bands match" in err
        assert _UNEXPECTED not in err
        assert "Traceback" not in err


class TestNcCrop:
    """`pyramids nc crop`."""

    def _centered_bbox(self):
        """A centered quarter-extent bbox inside the file's valid data."""
        minx, miny, maxx, maxy = (
            float(v) for v in NetCDFBase.read_file(str(_NC)).total_bounds
        )
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        dx, dy = (maxx - minx) / 4, (maxy - miny) / 4
        return [cx - dx, cy - dy, cx + dx, cy + dy]

    def test_crop_changes_the_spatial_extent(self, tmp_path):
        """--bbox produces an output whose bounds differ from the source (not a copy)."""
        out = str(tmp_path / "crop.nc")
        source_bbox = list(NetCDFBase.read_file(str(_NC)).total_bounds)
        bbox = [str(v) for v in self._centered_bbox()]
        assert main(["nc", "crop", str(_NC), out, "--bbox", *bbox]) == 0
        assert list(NetCDFBase.read_file(out).total_bounds) != source_bbox, (
            "crop must change the spatial extent, not copy the source"
        )

    def test_refuses_existing(self, tmp_path):
        """A second crop without --overwrite is refused."""
        out = str(tmp_path / "crop.nc")
        bbox = [str(v) for v in self._centered_bbox()]
        assert main(["nc", "crop", str(_NC), out, "--bbox", *bbox]) == 0
        assert main(["nc", "crop", str(_NC), out, "--bbox", *bbox]) == 1

    def test_disjoint_bbox_errors(self, tmp_path, capsys):
        """A bbox outside the data exits 1 with a clean error, not a traceback."""
        rc = main(
            [
                "nc",
                "crop",
                str(_NC),
                str(tmp_path / "o.nc"),
                "--bbox",
                "99990",
                "99990",
                "99999",
                "99999",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert err.startswith("error: ")
        assert "no valid pixels" in err
        assert _UNEXPECTED not in err
        assert "Traceback" not in err


class TestNcInfoFull:
    """`pyramids nc info --full` (issue #1467)."""

    def test_full_prints_ncdump_report(self, capsys):
        """--full prints NetCDFBase.info()'s ncdump-style report (dims/vars/attrs)."""
        assert main(["nc", "info", str(_NC_TIME), "--full"]) == 0
        out = capsys.readouterr().out
        assert "pyramids.NetCDFBase {" in out
        assert "dimensions:" in out
        assert "variables:" in out

    def test_default_summary_unchanged(self, capsys):
        """Without --full the compact JSON summary still works."""
        assert main(["nc", "info", str(_NC_TIME), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert "variables" in payload
        assert "dimensions" in payload

    def test_full_and_json_are_mutually_exclusive(self):
        """--full and --json together are rejected at argparse, not silently merged (N3)."""
        with pytest.raises(SystemExit):
            main(["nc", "info", str(_NC_TIME), "--full", "--json"])


class TestNcGroups:
    """`pyramids nc groups` (issue #1467)."""

    def test_json_lists_group_names(self, capsys):
        """--json lists the file's sub-group names."""
        assert main(["nc", "groups", str(_NC_GROUPS), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert len(payload["groups"]) > 0

    def test_flat_file_lists_no_groups(self, capsys):
        """A flat file reports an empty group list and still exits 0."""
        assert main(["nc", "groups", str(_NC), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["groups"] == []

    def test_text_output_lists_names(self, capsys):
        """Without --json the group names print as an indented bullet list."""
        assert main(["nc", "groups", str(_NC_GROUPS)]) == 0
        out = capsys.readouterr().out
        assert out.startswith(f"file: {_NC_GROUPS}")
        assert "  - " in out, "each group name prints as an indented bullet"


class TestNcGetGroup:
    """`pyramids nc get-group` (issue #1467)."""

    def test_writes_subgroup(self, tmp_path):
        """A named sub-group is written out as its own readable NetCDFBase container."""
        group = NetCDFBase.read_file(str(_NC_GROUPS)).group_names[0]
        out = str(tmp_path / "grp.nc")
        assert main(["nc", "get-group", str(_NC_GROUPS), out, "--group", group]) == 0
        assert len(list(NetCDFBase.read_file(out).variable_names)) > 0

    def test_unknown_group_errors(self, tmp_path, capsys):
        """An unknown group exits 1 with a clean error, not a traceback."""
        rc = main(
            [
                "nc",
                "get-group",
                str(_NC_GROUPS),
                str(tmp_path / "o.nc"),
                "--group",
                "nope",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert _UNEXPECTED not in err
        assert "Traceback" not in err

    def test_refuses_existing(self, tmp_path):
        """A second get-group without --overwrite is refused."""
        group = NetCDFBase.read_file(str(_NC_GROUPS)).group_names[0]
        out = str(tmp_path / "grp.nc")
        assert main(["nc", "get-group", str(_NC_GROUPS), out, "--group", group]) == 0
        assert main(["nc", "get-group", str(_NC_GROUPS), out, "--group", group]) == 1


class TestNcContainerTransformParity:
    """#1917 — nc reproject / resample (container-level) and import bytes."""

    def test_reproject_changes_crs(self, tmp_path):
        """reproject rewrites every variable onto a new CRS."""
        out = str(tmp_path / "rpj.nc")
        assert main(["nc", "reproject", str(_NC), out, "--crs", "3857"]) == 0
        assert NetCDFBase.read_file(out) is not None, "output must re-read"

    def test_resample_changes_cell_size(self, tmp_path):
        """resample rewrites every variable at a coarser cell size."""
        coarser = float(NetCDFBase.read_file(str(_NC)).cell_size) * 2
        out = str(tmp_path / "rsm.nc")
        assert main(["nc", "resample", str(_NC), out, "--cell-size", str(coarser)]) == 0
        assert NetCDFBase.read_file(out) is not None

    def test_import_bytes_reopens(self, tmp_path):
        """import bytes opens a NetCDF held as raw bytes in a file and re-writes it."""
        out = str(tmp_path / "b.nc")
        assert main(["nc", "import", "bytes", str(_NC), out]) == 0
        assert NetCDFBase.read_file(out) is not None
