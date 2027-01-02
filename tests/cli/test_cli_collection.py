"""Tests for the ``pyramids collection`` command group (M-5, #1469)."""

from __future__ import annotations

import argparse
import glob as _glob
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pyramids.base._errors import AlignmentError
from pyramids.base.georeference import GeoReference
from pyramids.cli import main
from pyramids.cli_collection import _coerce_time_tokens, _open_collection
from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection


def _stack_with(tmp_path, *, epsg: int, no_data: float) -> str:
    """Write three co-registered 3x3 rasters and return a glob matching them.

    Args:
        tmp_path: pytest temp dir.
        epsg: CRS of the stack.
        no_data: no-data sentinel stamped on each raster.

    Returns:
        str: A glob matching the three written rasters.
    """
    for index in range(3):
        Dataset.from_array(
            np.full((3, 3), float(index), dtype="float32"),
            no_data_value=no_data,
            geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=epsg),
        ).to_file(str(tmp_path / f"s{index}.tif"))
    return str(tmp_path / "s*.tif")


def _dated_stack(tmp_path) -> str:
    """Write three dated 4x4 rasters whose names carry a parseable timestamp.

    Args:
        tmp_path: pytest temp dir.

    Returns:
        str: A glob matching the three ``YYYY.MM.DD.tif`` rasters.
    """
    for day in (1, 2, 3):
        Dataset.from_array(
            np.full((4, 4), float(day), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        ).to_file(str(tmp_path / f"2022.01.0{day}.tif"))
    return str(tmp_path / "2022.01.0*.tif")


class TestOutputDirectoryGuard:
    """Every `collection` verb that fills a directory refuses a populated one."""

    pytestmark = pytest.mark.core

    @pytest.mark.parametrize(
        "verb, options",
        [
            (["resample"], ["--freq", "MS"]),
            (["export", "file"], []),
            (["export", "cog"], []),
            (["reproject"], ["--crs", "3857"]),
            (["crop"], ["--bbox", "0", "0", "1", "1"]),
            (["clip"], []),
            (["align"], ["--reference", "reference.tif"]),
        ],
        ids=lambda value: "-".join(value) or "no-options",
    )
    def test_populated_directory_is_refused(self, tmp_path, capsys, verb, options):
        """The verb exits 1 naming --overwrite and leaves the directory as it was."""
        existing = tmp_path / "keep.tif"
        existing.write_text("keep me")
        argv = ["collection", *verb, "no_such_*.tif", str(tmp_path), *options]
        assert main(argv) == 1, "a populated output directory must be refused"
        assert "is not empty; pass --overwrite" in capsys.readouterr().err
        assert [item.name for item in tmp_path.iterdir()] == ["keep.tif"]
        assert existing.read_text() == "keep me", "the existing file was changed"


class TestCollectionInfo:
    """`pyramids collection info` — metadata only, so it runs in the core wheel env."""

    pytestmark = pytest.mark.core

    def test_json_summary(self, cli_stack, capsys):
        """--json summarises the stack (count, CRS, grid)."""
        assert main(["collection", "info", cli_stack, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["rasters"] == 3
        assert payload["epsg"] == 4326
        assert (payload["rows"], payload["columns"]) == (4, 4)
        assert payload["same_grid"] is True, "the fixture stack shares one grid"

    def test_json_reports_no_grid_answer_for_a_store(
        self, tmp_path, monkeypatch, capsys
    ):
        """same_grid is null for --source zarr, whose members the check does not reach."""
        stack = _two_file_stack(tmp_path, **_MIXED["crs"])
        args = argparse.Namespace(glob=stack, source="files", date_format=None)
        monkeypatch.setattr(
            DatasetCollection, "from_zarr", lambda *a, **k: _open_collection(args)
        )
        assert (
            main(["collection", "info", "store.zarr", "--source", "zarr", "--json"])
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["same_grid"] is None, "a store is not checked file by file"

    def test_json_reports_a_mixed_stack(self, tmp_path, capsys):
        """same_grid is false when the rasters do not share a grid, and info still exits 0."""
        stack = _two_file_stack(tmp_path, **_MIXED["crs"])
        assert main(["collection", "info", stack, "--json"]) == 0, (
            "info must not refuse"
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["same_grid"] is False, "the second raster is in another CRS"
        assert payload["epsg"] == 32618, (
            "the other fields still describe the first raster"
        )

    @pytest.mark.parametrize("case", ["crs", None], ids=["mixed", "one-grid"])
    def test_json_reports_the_grid_of_an_archive(self, tmp_path, capsys, case):
        """The members of an archive are compared like files."""
        second = _MIXED["crs"] if case else _FIRST
        path = _archive(tmp_path, _two_file_stack(tmp_path, **second))
        argv = ["collection", "info", path, "--source", "archive", "--json"]
        assert main(argv) == 0
        assert json.loads(capsys.readouterr().out)["same_grid"] is (case is None)

    def test_same_grid_is_about_the_grid_only(self, tmp_path, capsys):
        """Rasters with 1 and 2 bands can be on one grid, as `raster advanced same-grid` says."""
        stack = _two_file_stack(tmp_path, **_FIRST)
        grid = GeoReference(geo=_WEST, epsg=32618)
        two_bands = Dataset.from_array(np.ones((2, 2, 3), "float32"), geo_ref=grid)
        two_bands.io.to_file(str(tmp_path / "b_2022-06-02.tif"))
        assert main(["collection", "info", stack, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["same_grid"] is True

    def test_text_summary(self, cli_stack, capsys):
        """The default (non-JSON) form prints one key per line."""
        assert main(["collection", "info", cli_stack]) == 0
        out = capsys.readouterr().out
        assert "rasters: 3" in out
        assert "epsg: 4326" in out

    def test_empty_glob_errors(self, tmp_path, capsys):
        """A glob matching nothing exits 1 with a clear message."""
        rc = main(["collection", "info", str(tmp_path / "none*.tif")])
        assert rc == 1
        assert "no rasters matched" in capsys.readouterr().err


_WEST = (500000.0, 1000.0, 0.0, 500000.0, 0.0, -1000.0)
_FIFTY_KM_EAST = (550000.0, 1000.0, 0.0, 500000.0, 0.0, -1000.0)
_MIXED = {
    "crs": {"epsg": 32636, "geo": _WEST, "shape": (2, 3)},
    "shape": {"epsg": 32618, "geo": _WEST, "shape": (3, 4)},
    "origin": {"epsg": 32618, "geo": _FIFTY_KM_EAST, "shape": (2, 3)},
}
_FIRST = {"epsg": 32618, "geo": _WEST, "shape": (2, 3)}
_MISMATCH = {
    "crs": "CRS EPSG:32636 != EPSG:32618",
    "shape": "shape (1, 3, 4) != (1, 2, 3)",
    "origin": "geotransform (550000.0",
}


def _two_file_stack(tmp_path, *, epsg: int, geo: tuple, shape: tuple) -> str:
    """Write a 2x3 raster in UTM 18N and a second one on the given grid.

    Args:
        tmp_path: pytest temp dir.
        epsg: CRS of the second raster.
        geo: Geotransform of the second raster.
        shape: Shape of the second raster.

    Returns:
        str: A glob matching both rasters, named so the 18N one sorts first.
    """
    for name, (its_epsg, its_geo, its_shape) in {
        "a_2022-06-01.tif": (32618, _WEST, (2, 3)),
        "b_2022-06-02.tif": (epsg, geo, shape),
    }.items():
        Dataset.from_array(
            np.ones(its_shape, dtype="float32"),
            geo_ref=GeoReference(geo=its_geo, epsg=its_epsg),
        ).io.to_file(str(tmp_path / name))
    return str(tmp_path / "[ab]_*.tif")


def _archive(tmp_path, stack: str) -> str:
    """Put the rasters that a glob matches into a zip file, and return its path."""
    path = tmp_path / "stack.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(_glob.glob(stack)):
            archive.write(name, Path(name).name)
    return str(path)


class TestCollectionOneGrid:
    """A verb that combines the same cell of every raster refuses a mixed stack (#2194)."""

    pytestmark = pytest.mark.core

    @pytest.mark.parametrize("case", list(_MIXED), ids=list(_MIXED))
    def test_reduce_refuses_and_writes_nothing(self, tmp_path, capsys, case):
        """reduce exits 1, names the file and the mismatch, and writes no raster."""
        stack = _two_file_stack(tmp_path, **_MIXED[case])
        out = tmp_path / "sum.tif"
        rc = main(["collection", "reduce", stack, str(out), "--reduce", "sum"])
        err = capsys.readouterr().err
        assert rc == 1, f"a mixed stack must be refused, got exit {rc}"
        assert _MISMATCH[case] in err, (
            f"the error should name the mismatch, got: {err!r}"
        )
        assert "b_2022-06-02.tif" in err, (
            f"the error should name the file, got: {err!r}"
        )
        assert "unexpected failure" not in err, (
            f"leaked the internal-bug branch: {err!r}"
        )
        assert not out.exists(), "a refused reduction must write nothing"

    @pytest.mark.parametrize(
        "verb, options",
        [
            (["resample"], ["--freq", "MS"]),
            (["analytics", "mann-kendall"], []),
            (["analytics", "cumsum"], []),
            (["analytics", "cumsum"], []),
            (["export", "netcdf"], []),
            (["export", "zarr"], []),
        ],
        ids=lambda value: "-".join(value) or "no-options",
    )
    def test_every_combining_verb_refuses(self, tmp_path, capsys, verb, options):
        """resample, both analytics writers and the cube exports refuse a mixed stack too.

        `mann-kendall` writes one raster and `cumsum` a whole stack, which are the two
        places the analytics group opens its input.
        """
        stack = _two_file_stack(tmp_path, **_MIXED["crs"])
        argv = ["collection", *verb, stack, str(tmp_path / "out"), *options]
        assert main(argv) == 1, f"{verb} must refuse a mixed stack"
        err = capsys.readouterr().err
        assert "CRS EPSG:32636 != EPSG:32618" in err, f"not the grid error: {err!r}"

    def test_an_archive_is_refused_too(self, tmp_path, capsys):
        """A mixed stack is no better inside a zip file."""
        path = _archive(tmp_path, _two_file_stack(tmp_path, **_MIXED["crs"]))
        out = tmp_path / "cube.nc"
        argv = ["collection", "export", "netcdf", path, str(out), "--source", "archive"]
        assert main(argv) == 1
        assert "CRS EPSG:32636 != EPSG:32618" in capsys.readouterr().err
        assert not out.exists()

    def test_merge_still_joins_two_tiles(self, tmp_path):
        """Two tiles of 2 x 3 cells side by side make one raster of 2 x 6."""
        beside = (503000.0, 1000.0, 0.0, 500000.0, 0.0, -1000.0)
        stack = _two_file_stack(tmp_path, epsg=32618, geo=beside, shape=(2, 3))
        out = str(tmp_path / "merged.tif")
        assert main(["collection", "merge", stack, out]) == 0
        merged = Dataset.read_file(out)
        assert (merged.rows, merged.columns) == (2, 6)

    def test_an_aligned_stack_still_opens(self, tmp_path):
        """The check passes a stack that does share one grid."""
        stack = _two_file_stack(tmp_path, epsg=32618, geo=_WEST, shape=(2, 3))
        args = argparse.Namespace(glob=stack, source="files", date_format=None)
        coll = _open_collection(args, same_grid=True)
        assert coll.time_length == 2, (
            f"both rasters belong to the stack, got {coll.time_length}"
        )

    def test_a_mosaicking_verb_opens_a_mixed_stack(self, tmp_path):
        """merge, align, reproject, crop, clip and `export file` are made for mixed input."""
        stack = _two_file_stack(tmp_path, **_MIXED["origin"])
        args = argparse.Namespace(glob=stack, source="files", date_format=None)
        assert _open_collection(args).time_length == 2, "the default must not validate"
        with pytest.raises(AlignmentError):
            _open_collection(args, same_grid=True)


class TestCollectionCropRequiresOneTarget:
    """`collection crop` requires exactly one of --mask / --bbox up front (N1)."""

    def test_neither_is_an_argparse_error(self):
        """Passing neither --mask nor --bbox fails at argparse (SystemExit 2)."""
        with pytest.raises(SystemExit):
            main(["collection", "crop", "stack/*.tif", "out"])

    def test_both_is_an_argparse_error(self):
        """Passing both --mask and --bbox is rejected as mutually exclusive."""
        with pytest.raises(SystemExit):
            main(
                [
                    "collection",
                    "crop",
                    "stack/*.tif",
                    "out",
                    "--mask",
                    "m.tif",
                    "--bbox",
                    "0",
                    "0",
                    "2",
                    "2",
                ]
            )


class TestCollectionResamplePattern:
    """`collection resample` validates --pattern before touching the stack (N2)."""

    def test_unknown_placeholder_is_clean(self, tmp_path, capsys):
        """A --pattern placeholder other than {i} fails fast with a clean error."""
        out = str(tmp_path / "rs")
        rc = main(
            [
                "collection",
                "resample",
                "no/such/*.tif",
                out,
                "--freq",
                "1D",
                "--pattern",
                "{name}.tif",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1, "a bad pattern must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "placeholder" in err, f"message unclear: {err!r}"
        assert "{i}" in err, f"message unclear: {err!r}"

    def test_fixed_pattern_without_index_rejected(self, tmp_path, capsys):
        """A --pattern lacking {i} is rejected so windows cannot collide (L1)."""
        out = str(tmp_path / "rs")
        rc = main(
            [
                "collection",
                "resample",
                "no/such/*.tif",
                out,
                "--freq",
                "1D",
                "--pattern",
                "fixed.tif",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1, "a fixed pattern must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "{i}" in err, f"message should require {{i}}, got: {err!r}"


class TestCollectionToCogPattern:
    """`collection export cog` validates --pattern up front, like resample (M1/L1)."""

    def test_unknown_placeholder_is_clean(self, tmp_path, capsys):
        """An unknown --pattern placeholder fails fast with a clean error (M1)."""
        out = str(tmp_path / "cog")
        rc = main(
            [
                "collection",
                "export",
                "cog",
                "no/such/*.tif",
                out,
                "--pattern",
                "{bad}.tif",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1, "a bad pattern must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "placeholder" in err, f"message unclear: {err!r}"

    def test_fixed_pattern_without_index_rejected(self, tmp_path, capsys):
        """A --pattern lacking {i} is rejected so slices cannot collide (L1)."""
        out = str(tmp_path / "cog")
        rc = main(
            [
                "collection",
                "export",
                "cog",
                "no/such/*.tif",
                out,
                "--pattern",
                "{name}.tif",
            ]
        )
        err = capsys.readouterr().err
        assert rc == 1, "a fixed pattern must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "{i}" in err, f"message should require {{i}}, got: {err!r}"

    def test_nonempty_output_dir_refused(self, tmp_path, capsys):
        """A non-empty output dir is refused up front, for parity with siblings (L2)."""
        out = tmp_path / "cog"
        out.mkdir()
        (out / "stale.txt").write_text("x", encoding="utf-8")
        rc = main(["collection", "export", "cog", "no/such/*.tif", str(out)])
        err = capsys.readouterr().err
        assert rc == 1, "a non-empty output dir must be refused"
        assert "not empty" in err, f"should be the output-dir guard, got: {err!r}"


class TestLazyExtraContract:
    """A missing backend exits 1 cleanly, never 'unexpected failure' (M1)."""

    def test_source_zarr_missing_extra_is_clean(self, monkeypatch, capsys):
        """A raw ImportError from from_zarr becomes a clean one-line error."""

        def _raise_import(*_a, **_k):
            raise ImportError("No module named 'zarr'")

        monkeypatch.setattr(DatasetCollection, "from_zarr", _raise_import)
        rc = main(["collection", "info", "store.zarr", "--source", "zarr"])
        err = capsys.readouterr().err
        assert rc == 1, "a missing extra must exit 1"
        assert "unexpected failure" not in err, f"leaked internal-bug branch: {err!r}"
        assert "pip install pyramids-lazy" in err, (
            f"error should name the backend install command, got: {err!r}"
        )


def _local_items(tmp_path) -> list[dict]:
    """Build three STAC item dicts over real local 3x3 rasters, in datetime order.

    Args:
        tmp_path: pytest temp directory.

    Returns:
        list[dict]: Three item dicts whose single ``data`` asset points at a local GeoTIFF.
    """
    feats = []
    for index in range(3):
        path = str(tmp_path / f"scene{index}.tif")
        Dataset.from_array(
            np.full((3, 3), float(index + 1), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0.0, 3.0), cell_size=1.0, epsg=4326),
        ).io.to_file(path)
        feats.append(
            {
                "type": "Feature",
                "id": f"scene{index}",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [3, 0], [3, 3], [0, 3], [0, 0]]],
                },
                "bbox": [0.0, 0.0, 3.0, 3.0],
                "properties": {"datetime": f"2023-06-0{index + 1}T00:00:00Z"},
                "assets": {"data": {"href": path, "type": "image/tiff"}},
                "stac_extensions": [],
            }
        )
    return feats


def _items_json(tmp_path, feats, *, as_list: bool = False) -> str:
    """Write ``feats`` to a JSON file, as a FeatureCollection or a bare list.

    Args:
        tmp_path: pytest temp directory.
        feats: The item dicts.
        as_list: Write a bare JSON list instead of a FeatureCollection wrapper.

    Returns:
        str: Path to the written JSON file.
    """
    path = str(tmp_path / "items.json")
    payload = feats if as_list else {"type": "FeatureCollection", "features": feats}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


class TestCollectionImportStac:
    """`collection import stac` — build a cube from a saved ItemCollection JSON (#1542)."""

    pytestmark = pytest.mark.core

    def test_writes_a_cube_from_a_feature_collection(self, tmp_path):
        """A FeatureCollection of local-asset items writes a non-empty NetCDF cube."""
        items = _items_json(tmp_path, _local_items(tmp_path))
        out = str(tmp_path / "cube.nc")
        assert (
            main(["collection", "import", "stac", items, out, "--asset", "data"]) == 0
        )
        assert os.path.exists(out)
        assert os.path.getsize(out) > 0

    def test_accepts_a_bare_item_list(self, tmp_path):
        """A bare JSON list of items (no FeatureCollection wrapper) is also accepted."""
        items = _items_json(tmp_path, _local_items(tmp_path), as_list=True)
        out = str(tmp_path / "cube.nc")
        assert (
            main(["collection", "import", "stac", items, out, "--asset", "data"]) == 0
        )
        assert os.path.exists(out)

    def test_accepts_a_single_feature(self, tmp_path):
        """A single GeoJSON ``Feature`` (no ``features`` key) is wrapped and read (L2)."""
        feature = _local_items(tmp_path)[0]
        path = str(tmp_path / "one.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(feature, handle)
        out = str(tmp_path / "cube.nc")
        assert main(["collection", "import", "stac", path, out, "--asset", "data"]) == 0
        assert os.path.exists(out)

    def test_rejects_an_unknown_json_shape(self, tmp_path, capsys):
        """A JSON object that is neither a FeatureCollection, list, nor Feature errors cleanly (L2)."""
        path = str(tmp_path / "bad.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"not": "stac"}, handle)
        rc = main(
            [
                "collection",
                "import",
                "stac",
                path,
                str(tmp_path / "x.nc"),
                "--asset",
                "data",
            ]
        )
        assert rc == 1
        assert "not a STAC" in capsys.readouterr().err

    def test_rejects_a_non_list_features_value(self, tmp_path, capsys):
        """A `features` key whose value is not a list falls through to the clean error (R2 N1)."""
        path = str(tmp_path / "bad.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"type": "FeatureCollection", "features": "oops"}, handle)
        rc = main(
            [
                "collection",
                "import",
                "stac",
                path,
                str(tmp_path / "x.nc"),
                "--asset",
                "data",
            ]
        )
        assert rc == 1
        assert "not a STAC" in capsys.readouterr().err

    def test_max_items_runs_end_to_end(self, tmp_path):
        """`--max-items 1` runs end-to-end and writes a cube (offline integration)."""
        items = _items_json(tmp_path, _local_items(tmp_path))
        out = str(tmp_path / "cube.nc")
        argv = [
            "collection",
            "import",
            "stac",
            items,
            out,
            "--asset",
            "data",
            "--max-items",
            "1",
        ]
        assert main(argv) == 0
        assert os.path.exists(out)

    def test_bbox_and_groupby_run_end_to_end(self, tmp_path):
        """`--bbox` (covering all items) and `--groupby id` run end-to-end and write a cube."""
        items = _items_json(tmp_path, _local_items(tmp_path))
        out = str(tmp_path / "cube.nc")
        argv = [
            "collection",
            "import",
            "stac",
            items,
            out,
            "--asset",
            "data",
            "--bbox",
            "0",
            "0",
            "3",
            "3",
            "--groupby",
            "id",
        ]
        assert main(argv) == 0
        assert os.path.exists(out)

    def test_optional_flags_are_forwarded_to_from_stac(self, tmp_path, monkeypatch):
        """`--asset`/`--bbox`/`--max-items`/`--groupby` reach `from_stac` as the right types (M1).

        The end-to-end tests above would still pass if a flag were silently dropped, so this
        stubs `from_stac` and asserts each option is actually forwarded, with `--bbox` becoming a
        4-tuple, `--max-items` an int, and a multi-key `--asset` a list.
        """
        captured: dict = {}

        class _FakeCube:
            def to_netcdf(self, path):
                captured["out"] = path

        def _fake_from_stac(items, asset, **kwargs):
            captured["items"] = items
            captured["asset"] = asset
            captured.update(kwargs)
            return _FakeCube()

        monkeypatch.setattr(
            DatasetCollection, "from_stac", staticmethod(_fake_from_stac)
        )
        items = _items_json(tmp_path, _local_items(tmp_path))
        out = str(tmp_path / "cube.nc")
        argv = [
            "collection",
            "import",
            "stac",
            items,
            out,
            "--asset",
            "B04,B03",
            "--bbox",
            "1",
            "2",
            "3",
            "4",
            "--max-items",
            "2",
            "--groupby",
            "id",
        ]
        assert main(argv) == 0
        assert isinstance(captured["items"], list)
        assert len(captured["items"]) == 3
        assert captured["asset"] == ["B04", "B03"]
        assert captured["bbox"] == (1.0, 2.0, 3.0, 4.0)
        assert captured["max_items"] == 2
        assert captured["groupby"] == "id"
        assert captured["out"] == out

    def test_bbox_defaults_to_none_when_omitted(self, tmp_path, monkeypatch):
        """Without `--bbox`/`--max-items`/`--groupby`, `from_stac` receives None for each (M1)."""
        captured: dict = {}

        def _fake_from_stac(items, asset, **kwargs):
            captured.update(kwargs)

            class _FakeCube:
                def to_netcdf(self, path):
                    captured["out"] = path

            return _FakeCube()

        monkeypatch.setattr(
            DatasetCollection, "from_stac", staticmethod(_fake_from_stac)
        )
        items = _items_json(tmp_path, _local_items(tmp_path))
        argv = [
            "collection",
            "import",
            "stac",
            items,
            str(tmp_path / "c.nc"),
            "--asset",
            "data",
        ]
        assert main(argv) == 0
        assert captured["bbox"] is None
        assert captured["max_items"] is None
        assert captured["groupby"] is None

    def test_requires_an_asset(self, tmp_path):
        """`--asset` is required; argparse rejects the call without it."""
        items = _items_json(tmp_path, _local_items(tmp_path))
        with pytest.raises(SystemExit):
            main(["collection", "import", "stac", items, str(tmp_path / "x.nc")])

    def test_refuses_an_existing_output(self, tmp_path, capsys):
        """Without `--overwrite`, writing over an existing file exits 1 with a clear error."""
        items = _items_json(tmp_path, _local_items(tmp_path))
        out = str(tmp_path / "cube.nc")
        assert (
            main(["collection", "import", "stac", items, out, "--asset", "data"]) == 0
        )
        capsys.readouterr()
        rc = main(["collection", "import", "stac", items, out, "--asset", "data"])
        assert rc == 1
        assert "already exists" in capsys.readouterr().err


class TestCollectionImportPoint:
    """`collection import point` — forwards args to `DatasetCollection.from_point` (#1542).

    The real call needs the ``[stac]`` extra and a live endpoint, so these tests stub
    ``from_point`` and assert the CLI marshals the arguments and writes the cube.
    """

    pytestmark = pytest.mark.core

    @staticmethod
    def _patch(monkeypatch, captured):
        """Replace `from_point` with a stub recording its arguments (returns a fake cube)."""

        class _FakeCube:
            def to_netcdf(self, path):
                captured["out"] = path

        def _fake_from_point(lat, lon, **kwargs):
            captured["lat"] = lat
            captured["lon"] = lon
            captured.update(kwargs)
            return _FakeCube()

        monkeypatch.setattr(
            DatasetCollection, "from_point", staticmethod(_fake_from_point)
        )

    def _base_argv(self, out, *extra):
        """The minimal required `import point` argv, writing to `out`."""
        return [
            "collection",
            "import",
            "point",
            out,
            "--lat",
            "40",
            "--lon",
            "-3",
            "--collection",
            "sentinel-2-l2a",
            "--bands",
            "B04,B03",
            "--start",
            "2023-01-01",
            "--end",
            "2023-03-01",
            "--edge-size",
            "128",
            "--resolution",
            "10",
            *extra,
        ]

    def test_forwards_all_arguments_and_writes(self, tmp_path, monkeypatch):
        """Each scalar flag reaches `from_point`, and the cube is written to `output`."""
        captured: dict = {}
        self._patch(monkeypatch, captured)
        out = str(tmp_path / "pt.nc")
        assert main(self._base_argv(out)) == 0
        assert (captured["lat"], captured["lon"]) == (40.0, -3.0)
        assert captured["collection"] == "sentinel-2-l2a"
        assert captured["bands"] == ["B04", "B03"]
        assert (captured["start_date"], captured["end_date"]) == (
            "2023-01-01",
            "2023-03-01",
        )
        assert (captured["edge_size"], captured["resolution"]) == (128, 10.0)
        assert captured["units"] == "px"
        assert captured["align"] is True
        assert captured["stac"] is None, "the default --stac (None) must be forwarded"
        assert captured["out"] == out

    def test_single_band_is_passed_as_a_string(self, tmp_path, monkeypatch):
        """A single `--bands` key forwards as a bare string, not a one-element list."""
        captured: dict = {}
        self._patch(monkeypatch, captured)
        argv = self._base_argv(str(tmp_path / "pt.nc"))
        argv[argv.index("B04,B03")] = "B04"
        assert main(argv) == 0
        assert captured["bands"] == "B04"

    def test_band_whitespace_and_trailing_comma_are_stripped(
        self, tmp_path, monkeypatch
    ):
        """Spaces around keys and a trailing comma are stripped, not forwarded (L1)."""
        captured: dict = {}
        self._patch(monkeypatch, captured)
        argv = self._base_argv(str(tmp_path / "pt.nc"))
        argv[argv.index("B04,B03")] = "B04, B03,"
        assert main(argv) == 0
        assert captured["bands"] == ["B04", "B03"]

    def test_no_align_and_query_are_forwarded(self, tmp_path, monkeypatch):
        """`--no-align` sets align False and `--query` is parsed from JSON to a dict."""
        captured: dict = {}
        self._patch(monkeypatch, captured)
        out = str(tmp_path / "pt.nc")
        argv = self._base_argv(
            out, "--no-align", "--query", '{"eo:cloud_cover": {"lt": 10}}'
        )
        assert main(argv) == 0
        assert captured["align"] is False
        assert captured["query"] == {"eo:cloud_cover": {"lt": 10}}

    def test_requires_the_core_flags(self, tmp_path, monkeypatch):
        """Omitting a required flag (here `--collection`) is rejected by argparse."""
        captured: dict = {}
        self._patch(monkeypatch, captured)
        with pytest.raises(SystemExit):
            main(
                [
                    "collection",
                    "import",
                    "point",
                    str(tmp_path / "pt.nc"),
                    "--lat",
                    "40",
                    "--lon",
                    "-3",
                    "--bands",
                    "B04",
                    "--start",
                    "2023-01-01",
                    "--end",
                    "2023-03-01",
                    "--edge-size",
                    "128",
                    "--resolution",
                    "10",
                ]
            )

    def test_refuses_an_existing_output(self, tmp_path, monkeypatch, capsys):
        """Without `--overwrite`, an existing output exits 1 before any network call."""
        captured: dict = {}
        self._patch(monkeypatch, captured)
        out = str(tmp_path / "pt.nc")
        with open(out, "w", encoding="utf-8") as handle:
            handle.write("x")
        rc = main(self._base_argv(out))
        assert rc == 1
        assert "already exists" in capsys.readouterr().err
        assert "out" not in captured, "from_point must not run when the output exists"


def _plain_stack(tmp_path, n=6):
    """Write ``n`` co-registered 3x3 rasters (value == index) and return their glob."""
    for index in range(n):
        Dataset.from_array(
            np.full((3, 3), float(index), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
        ).io.to_file(str(tmp_path / f"a{index}.tif"))
    return str(tmp_path / "a*.tif")


_TIMES6 = ",".join(f"2020-0{m}-01" for m in range(1, 7))


class TestCollectionAnalytics:
    """`pyramids collection analytics …` (issue #1899).

    Thin CLI exposure of the DatasetCollection time-series analytics; the maths is
    covered by the collection unit tests. Verb/flag spellings mirror the nc/mesh ops.
    """

    @pytest.mark.parametrize(
        "argv_tail, needs_times",
        [
            (["mann-kendall", "--alpha", "0.05"], True),
            (["harmonic", "--n-harmonics", "1", "--period", "6"], True),
            (["polyfit", "--deg", "1"], True),
            (["integrate"], True),
            (["weighted", "--weights", "1,1,1,1,1,1"], False),
            (["argmax"], False),
            (["argmin"], False),
            (["idxmax"], True),
            (["idxmin"], True),
        ],
    )
    def test_raster_out_verbs(self, tmp_path, argv_tail, needs_times):
        """Each single-raster analytics verb writes a readable raster."""
        src = _plain_stack(tmp_path)
        out = str(tmp_path / "out.tif")
        extra = ["--times", _TIMES6] if needs_times else []
        rc = main(
            ["collection", "analytics", argv_tail[0], src, out, *argv_tail[1:], *extra]
        )
        assert rc == 0, f"collection analytics {argv_tail[0]} should exit 0"
        assert os.path.exists(out), "a raster output must be written"
        assert Dataset.read_file(out) is not None

    @pytest.mark.parametrize(
        "argv_tail, needs_times",
        [
            (["rank", "--pct"], False),
            (["diff", "--n", "1"], False),
            (["cumsum"], False),
            (["cumprod"], False),
            (["ffill"], False),
            (["bfill"], False),
            (["shift", "--periods", "1"], False),
            (["pad", "--after", "1"], False),
            (["dropna", "--how", "any"], False),
            (["rolling", "--window", "2"], False),
            (["rolling-exp", "--alpha", "0.5"], False),
            (["anomaly", "--climatology", "month"], True),
            (["interpolate-na", "--method", "linear"], True),
            (["differentiate"], True),
            (["cumulative-integrate"], True),
        ],
    )
    def test_stack_out_verbs(self, tmp_path, argv_tail, needs_times):
        """Each per-timestep analytics verb writes a non-empty output directory."""
        src = _plain_stack(tmp_path)
        out = str(tmp_path / "outdir")
        extra = ["--times", _TIMES6] if needs_times else []
        rc = main(
            ["collection", "analytics", argv_tail[0], src, out, *argv_tail[1:], *extra]
        )
        assert rc == 0, f"collection analytics {argv_tail[0]} should exit 0"
        assert os.path.isdir(out), "a stack output dir must exist"
        assert os.listdir(out), "a stack output dir must be populated"

    def test_interp_onto_new_times(self, tmp_path):
        """interp maps the stack onto an explicit numeric --new-times set."""
        src = _plain_stack(tmp_path)
        out = str(tmp_path / "interp")
        rc = main(
            [
                "collection",
                "analytics",
                "interp",
                src,
                out,
                "--times",
                "0,1,2,3,4,5",
                "--new-times",
                "0.5,1.5,2.5",
            ]
        )
        assert rc == 0, "interp should exit 0"
        assert os.path.isdir(out), "interp output dir must exist"
        assert os.listdir(out), "interp output dir must be populated"

    def test_mann_kendall_without_times_errors(self, tmp_path, capsys):
        """A stack with no time axis and no --times is a clean error, not a crash."""
        src = _plain_stack(tmp_path)
        rc = main(
            ["collection", "analytics", "mann-kendall", src, str(tmp_path / "o.tif")]
        )
        assert rc != 0, "missing times must fail cleanly"
        assert "Traceback" not in capsys.readouterr().err


class TestCoerceTimeTokens:
    """`_coerce_time_tokens` picks the scale `DatasetCollection.interp` needs (#1899).

    The `interp` round-trip above only drives the all-numeric path; this pins the date-string
    fallback that turns non-numeric tokens into a `datetime64` axis.
    """

    def test_numeric_tokens_become_floats(self):
        """All-numeric tokens are used as floats (the common interp path)."""
        assert _coerce_time_tokens(["0", "1.5", "2"]) == [0.0, 1.5, 2.0], (
            "numeric tokens must coerce to floats"
        )

    def test_date_tokens_become_datetime64(self):
        """Non-numeric (date) tokens fall back to a datetime64 axis."""
        coerced = _coerce_time_tokens(["2020-01-01", "2020-02-01"])
        assert all(isinstance(value, np.datetime64) for value in coerced), (
            f"date tokens must coerce to datetime64, got {coerced}"
        )


@pytest.mark.plot
class TestCollectionPlotParity:
    """#1919 — collection plot / animate (cleopatra animation, headless)."""

    @staticmethod
    def _stack(tmp_path) -> str:
        """Write three co-registered 3x3 rasters and return a glob matching them."""
        for index in range(3):
            Dataset.from_array(
                np.full((3, 3), float(index), dtype="float32"),
                no_data_value=-9999.0,
                geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
            ).io.to_file(str(tmp_path / f"s{index}.tif"))
        return str(tmp_path / "s*.tif")

    def test_plot_writes_animation(self, tmp_path):
        """plot renders the stack as an animation file."""
        out = str(tmp_path / "anim.gif")
        assert main(["collection", "plot", self._stack(tmp_path), out]) == 0
        assert Path(out).exists()
        assert Path(out).stat().st_size > 0

    def test_animate_writes_animation(self, tmp_path):
        """animate is the same rendering under the cross-class name."""
        out = str(tmp_path / "anim2.gif")
        assert main(["collection", "animate", self._stack(tmp_path), out]) == 0
        assert Path(out).exists()
        assert Path(out).stat().st_size > 0
