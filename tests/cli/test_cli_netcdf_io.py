"""Tests for the ``pyramids nc`` I/O export, construction, and combine commands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pyramids import cli_netcdf_io
from pyramids._cli_shared import json_sanitize
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDFBase

_DATA = Path(__file__).parents[1] / "data" / "netcdf"
_NC = _DATA / "cf__12v__1d4-2d5-3d2-4d1__y-asc.nc"
# A gridded geographic CF file with a plain (lat, lon) MultiIndex to round-trip as a frame.
_NC_BANDS = _DATA / "cf__6v__1d2-2d4__geog__y-asc.nc"


def _cube(path: str, values: list[float], name: str = "t") -> str:
    """Write a clean single-variable HDF5 time cube and return ``path``.

    Args:
        path: Where to write the NetCDF (HDF5/netCDF-4, so kerchunk can read it).
        values: One value per time step (a 1x1 grid per step).
        name: The data variable's name.

    Returns:
        str: ``path``.
    """
    NetCDFBase.from_array(
        np.asarray(values, dtype="float64").reshape(len(values), 1, 1),
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 1.0, 0.0, -1.0), epsg=4326),
        variable_name=name,
        dims=ExtraDimensions(
            name="time", values=[float(i) for i in range(len(values))]
        ),
    ).to_file(path)
    return path


def _reject_non_finite(token):
    """A `parse_constant` hook that fails on any NaN/Infinity JSON token."""
    raise AssertionError(f"non-finite JSON token emitted: {token}")


class TestNcConvert:
    """`pyramids nc convert`."""

    def test_rewrites_as_netcdf(self, tmp_path):
        """convert re-writes the file as a readable NetCDFBase."""
        out = str(tmp_path / "out.nc")
        assert main(["nc", "export", "convert", str(_NC), out]) == 0
        assert Dataset.read_file(out) is not None

    def test_refuses_existing(self, tmp_path):
        """A second convert without --overwrite is refused."""
        out = str(tmp_path / "out.nc")
        assert main(["nc", "export", "convert", str(_NC), out]) == 0
        assert main(["nc", "export", "convert", str(_NC), out]) == 1


class TestNcToDataframe:
    """`pyramids nc export dataframe`."""

    def test_writes_csv(self, tmp_path):
        """export dataframe writes a non-empty CSV for the selected variable."""
        out = tmp_path / "out.csv"
        assert (
            main(["nc", "export", "dataframe", str(_NC), str(out), "--vars", "tas"])
            == 0
        )
        assert out.exists()
        assert out.stat().st_size > 0


class TestNcToDict:
    """`pyramids nc export dict`."""

    def test_json_structure(self, capsys):
        """--json emits the file's structure as strict-valid JSON with the expected keys."""
        assert main(["nc", "export", "dict", str(_NC), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out, parse_constant=_reject_non_finite)
        assert "data_vars" in payload
        assert "coords" in payload

    def test_plain_structure(self, capsys):
        """The plain form prints key: value lines for the structure."""
        assert main(["nc", "export", "dict", str(_NC)]) == 0
        assert "data_vars:" in capsys.readouterr().out


class TestNcFromDataframe:
    """`pyramids nc import dataframe` (issue #1467)."""

    def test_round_trips_from_csv(self, tmp_path):
        """A CSV written by export dataframe rebuilds into a readable cube."""
        csv = str(tmp_path / "frame.csv")
        assert main(["nc", "export", "dataframe", str(_NC_BANDS), csv]) == 0
        out = str(tmp_path / "rebuilt.nc")
        rc = main(
            [
                "nc",
                "import",
                "dataframe",
                csv,
                out,
                "--index-col",
                "lat",
                "lon",
                "--crs",
                "4326",
            ]
        )
        assert rc == 0
        assert NetCDFBase.read_file(out).epsg == 4326

    def test_refuses_existing(self, tmp_path):
        """A second import dataframe without --overwrite is refused."""
        csv = str(tmp_path / "frame.csv")
        assert main(["nc", "export", "dataframe", str(_NC_BANDS), csv]) == 0
        out = str(tmp_path / "rebuilt.nc")
        argv = [
            "nc",
            "import",
            "dataframe",
            csv,
            out,
            "--index-col",
            "lat",
            "lon",
            "--crs",
            "4326",
        ]
        assert main(argv) == 0
        assert main(argv) == 1

    def test_bad_index_cols_errors(self, tmp_path, capsys):
        """A tidy (single-index) frame exits 1 cleanly, not with a traceback."""
        csv = str(tmp_path / "frame.csv")
        assert main(["nc", "export", "dataframe", str(_NC_BANDS), csv]) == 0
        rc = main(
            [
                "nc",
                "import",
                "dataframe",
                csv,
                str(tmp_path / "o.nc"),
                "--index-col",
                "lat",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1
        assert "unexpected failure" not in err
        assert "Traceback" not in err


class TestNcFromDict:
    """`pyramids nc import dict` (issue #1467)."""

    def test_round_trips_from_json(self, tmp_path):
        """A JSON structure dump rebuilds into a cube with the same variables."""
        payload = NetCDFBase.read_file(str(_NC_BANDS)).to_dict(data=True)
        src = tmp_path / "dump.json"
        src.write_text(json.dumps(json_sanitize(payload)), encoding="utf-8")
        out = str(tmp_path / "rebuilt.nc")
        assert main(["nc", "import", "dict", str(src), out]) == 0
        assert "Band1" in list(NetCDFBase.read_file(out).variable_names)

    def test_refuses_existing(self, tmp_path):
        """A second import dict without --overwrite is refused."""
        payload = NetCDFBase.read_file(str(_NC_BANDS)).to_dict(data=True)
        src = tmp_path / "dump.json"
        src.write_text(json.dumps(json_sanitize(payload)), encoding="utf-8")
        out = str(tmp_path / "rebuilt.nc")
        assert main(["nc", "import", "dict", str(src), out]) == 0
        assert main(["nc", "import", "dict", str(src), out]) == 1


class TestNcConcat:
    """`pyramids nc concat` (issue #1467)."""

    def test_joins_along_time(self, tmp_path):
        """Two 2-step cubes join into one 4-step cube."""
        a = _cube(str(tmp_path / "a.nc"), [1.0, 2.0])
        b = _cube(str(tmp_path / "b.nc"), [3.0, 4.0])
        out = str(tmp_path / "cat.nc")
        rc = main(["nc", "import", "concat", out, "--inputs", a, b, "--dim", "time"])
        assert rc == 0
        assert NetCDFBase.read_file(out).dimension_sizes["time"] == 4

    def test_refuses_existing(self, tmp_path):
        """A second concat without --overwrite is refused."""
        a = _cube(str(tmp_path / "a.nc"), [1.0, 2.0])
        b = _cube(str(tmp_path / "b.nc"), [3.0, 4.0])
        out = str(tmp_path / "cat.nc")
        assert (
            main(["nc", "import", "concat", out, "--inputs", a, b, "--dim", "time"])
            == 0
        )
        assert (
            main(["nc", "import", "concat", out, "--inputs", a, b, "--dim", "time"])
            == 1
        )


class TestNcMerge:
    """`pyramids nc merge` (issue #1467)."""

    def test_unions_variables(self, tmp_path):
        """Two single-variable cubes on one grid merge into both variables."""
        a = _cube(str(tmp_path / "a.nc"), [1.0, 2.0], name="rain")
        b = _cube(str(tmp_path / "b.nc"), [3.0, 4.0], name="temp")
        out = str(tmp_path / "mg.nc")
        rc = main(["nc", "import", "merge", out, "--inputs", a, b])
        assert rc == 0
        names = list(NetCDFBase.read_file(out).variable_names)
        assert "rain" in names
        assert "temp" in names

    def test_refuses_existing(self, tmp_path):
        """A second merge without --overwrite is refused."""
        a = _cube(str(tmp_path / "a.nc"), [1.0, 2.0], name="rain")
        out = str(tmp_path / "mg.nc")
        assert main(["nc", "import", "merge", out, "--inputs", a]) == 0
        assert main(["nc", "import", "merge", out, "--inputs", a]) == 1


def _raise_import(*_a, **_k):
    """Stand in for a method whose backend import is missing."""
    raise ImportError("No module named 'kerchunk'")


class TestLazyExtraContract:
    """Missing-backend verbs exit 1 cleanly, never 'unexpected failure' (M1)."""

    def test_open_mf_missing_extra_is_clean(self, monkeypatch, capsys):
        """A raw ImportError from open_mfdataset becomes a clean one-line error."""
        monkeypatch.setattr(NetCDFBase, "open_mfdataset", _raise_import)
        rc = main(["nc", "import", "open-mf", "--paths", "a.nc", "--var", "t"])
        err = capsys.readouterr().err
        assert rc == 1, "a missing extra must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "pip install pyramids-lazy" in err, (
            f"error should name the backend install command, got: {err!r}"
        )

    def test_to_kerchunk_missing_extra_is_clean(self, monkeypatch, tmp_path, capsys):
        """A raw ImportError from to_kerchunk becomes a clean one-line error."""
        monkeypatch.setattr(NetCDFBase, "to_kerchunk", _raise_import)
        rc = main(["nc", "export", "kerchunk", str(_NC), str(tmp_path / "ref.json")])
        err = capsys.readouterr().err
        assert rc == 1, "a missing extra must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "pip install pyramids-lazy" in err, (
            f"error should name the backend install command, got: {err!r}"
        )


class TestNcToZarrNonRasterVariable:
    """`nc export zarr` refuses a variable GDAL exposes as a labeled array."""

    pytestmark = pytest.mark.core

    def test_labeled_array_variable_is_refused_by_name(self, tmp_path, capsys):
        """A non-raster variable exits 1 with the "not exposable" message, not an AttributeError.

        Test scenario:
            `AerosolOpticalThickness` in the 3-D sample file comes back from `get_variable`
            as a `LabeledArray`, which carries no `io` engine. The command must turn that
            into the one-line user error rather than letting the attribute access escape.
            This is the guard's false arm, which nothing covered before (#1698).
        """
        source = _DATA / "cf__40v__1d28-2d9-3d3__nc4.nc"
        out = str(tmp_path / "store.zarr")
        argv = [
            "nc",
            "export",
            "zarr",
            str(source),
            out,
            "--var",
            "AerosolOpticalThickness",
        ]
        assert main(argv) == 1, "a labeled-array variable must exit 1"
        err = capsys.readouterr().err
        assert "not exposable as a raster plane" in err, (
            f"error must name the labeled-array cause, got: {err!r}"
        )
        assert "AttributeError" not in err, (
            f"the guard must pre-empt the attribute access: {err!r}"
        )


class TestNcImportFromArray:
    """`pyramids nc import from-array` (issue #1907) — build a cube from a .npy array."""

    def test_2d_array_builds_single_variable(self, tmp_path):
        """A 2-D array placed by --top-left/--cell-size writes a one-variable NetCDF."""
        arr = str(tmp_path / "arr.npy")
        np.save(arr, np.arange(12.0).reshape(3, 4))
        out = str(tmp_path / "o.nc")
        rc = main(
            [
                "nc",
                "import",
                "from-array",
                arr,
                out,
                "--epsg",
                "4326",
                "--top-left",
                "0",
                "3",
                "--cell-size",
                "1",
                "--variable",
                "t",
            ]
        )
        assert rc == 0
        assert "t" in NetCDFBase.read_file(out).variable_names

    def test_3d_array_with_dim(self, tmp_path):
        """A 3-D array gets a leading band dimension from --dim-name/--dim-values."""
        arr = str(tmp_path / "cube.npy")
        np.save(arr, np.arange(24.0).reshape(2, 3, 4))
        out = str(tmp_path / "cube.nc")
        rc = main(
            [
                "nc",
                "import",
                "from-array",
                arr,
                out,
                "--epsg",
                "4326",
                "--top-left",
                "0",
                "3",
                "--cell-size",
                "1",
                "--variable",
                "v",
                "--dim-name",
                "time",
                "--dim-values",
                "0,1",
            ]
        )
        assert rc == 0
        assert dict(NetCDFBase.read_file(out).dimension_sizes).get("time") == 2

    def test_missing_placement_errors_cleanly(self, tmp_path, capsys):
        """No --geo and no --top-left/--cell-size is a clean error, not a crash."""
        arr = str(tmp_path / "arr.npy")
        np.save(arr, np.arange(12.0).reshape(3, 4))
        rc = main(
            [
                "nc",
                "import",
                "from-array",
                arr,
                str(tmp_path / "o.nc"),
                "--epsg",
                "4326",
            ]
        )
        assert rc != 0
        assert "Traceback" not in capsys.readouterr().err

    def test_refuses_existing_output(self, tmp_path, capsys):
        """A second write without --overwrite is refused (non-zero exit)."""
        arr = str(tmp_path / "arr.npy")
        np.save(arr, np.arange(12.0).reshape(3, 4))
        out = str(tmp_path / "o.nc")
        base = [
            "nc",
            "import",
            "from-array",
            arr,
            out,
            "--epsg",
            "4326",
            "--top-left",
            "0",
            "3",
            "--cell-size",
            "1",
        ]
        assert main(base) == 0
        assert main(base) != 0
        assert "already exists" in capsys.readouterr().err

    def test_geo_affine_placement_without_epsg(self, tmp_path):
        """--geo sets the affine directly, and --epsg may be omitted entirely."""
        arr = str(tmp_path / "arr.npy")
        np.save(arr, np.arange(12.0).reshape(3, 4))
        out = str(tmp_path / "geo.nc")
        rc = main(
            [
                "nc",
                "import",
                "from-array",
                arr,
                out,
                "--geo",
                "0",
                "1",
                "0",
                "3",
                "0",
                "-1",
                "--variable",
                "t",
            ]
        )
        assert rc == 0
        assert "t" in NetCDFBase.read_file(out).variable_names
