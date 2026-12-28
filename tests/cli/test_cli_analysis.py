"""Tests for the analysis verbs that `pyramids raster` and `pyramids mesh analysis` share.

What each verb computes is covered per side in `test_cli_dataset_analysis.py` and `test_cli_ugrid_analysis.py`.
These tests hold what the two sides must have in common, whichever verb it is.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids._cli_analysis import ANALYSIS_VERBS, Argument, Result, _contour_levels
from pyramids.base.georeference import GeoReference
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid import MeshDataset
from tests.cli.conftest import assert_one_line_error

pytestmark = pytest.mark.core

_REQUIRED = {
    ("raster", "sieve"): ["--threshold", "2"],
    ("raster", "cluster"): ["--lower", "1", "--upper", "9"],
    ("raster", "contour"): ["--interval", "5"],
    ("mesh", "sieve"): ["--threshold", "2"],
    ("mesh", "cluster"): ["--lower", "1", "--upper", "9"],
    ("mesh", "proximity"): ["--target-faces", "0"],
}
_GROUPS = {"raster": ["raster"], "mesh": ["mesh", "analysis"]}
_EACH_VERB_ON_EACH_SIDE = [
    pytest.param(side, verb, id=f"{side}-{verb.name}")
    for side in _GROUPS
    for verb in ANALYSIS_VERBS
]


@pytest.fixture
def sources(tmp_path) -> dict[str, str]:
    """A raster and a mesh file.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        dict[str, str]: The path of each, by side.
    """
    raster, mesh = str(tmp_path / "dem.tif"), str(tmp_path / "mesh.nc")
    Dataset.from_array(
        np.arange(64, dtype="float32").reshape(8, 8),
        no_data_value=-9999.0,
        geo_ref=GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326),
    ).io.to_file(raster)
    MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
        node_y=np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]]),
        data={"v": np.array([1.0, 2.0, 3.0, 4.0])},
        data_locations={"v": "face"},
    ).io.to_file(mesh)
    return {"raster": raster, "mesh": mesh}


def _command(side: str, verb, source: str, tmp_path) -> tuple[list[str], str]:
    """Return the argv that runs `verb` on `source`, and the path it writes.

    Args:
        side: `"raster"` or `"mesh"`.
        verb: The verb to run.
        source: The input file.
        tmp_path: Directory to write into.

    Returns:
        tuple[list[str], str]: The argv and the output path.
    """
    suffix = {"raster": ".tif", "mesh": ".nc"}[side]
    if getattr(verb, side).result is Result.FEATURES:
        suffix = ".geojson"
    output = str(tmp_path / f"out{suffix}")
    required = _REQUIRED.get((side, verb.name), [])
    return [*_GROUPS[side], verb.name, source, output, *required], output


def _fail_with(error: Exception):
    """Return a stand-in for an engine method that raises `error`.

    Args:
        error: What to raise.
    """

    def method(*_args, **_kwargs):
        raise error

    return method


@pytest.mark.parametrize("side, verb", _EACH_VERB_ON_EACH_SIDE)
class TestEachVerbOnEachSide:
    """The two sides run one implementation, so they answer alike."""

    @pytest.mark.parametrize(
        "error",
        [KeyError("no such name"), IndexError("no such name")],
        ids=["key", "index"],
    )
    def test_a_failed_lookup_is_a_user_error(
        self, side, verb, error, sources, tmp_path, monkeypatch, capsys
    ):
        """A lookup error from the engine is a one-line error, not an internal failure.

        Args:
            side: `"raster"` or `"mesh"`.
            verb: The verb to run.
            error: What the engine method raises.
            sources: The input files.
            tmp_path: Directory to write into.
            monkeypatch: Replaces the engine method.
            capsys: Captures stderr.
        """
        model = {"raster": Dataset, "mesh": MeshDataset}[side]
        engine, method = verb.engine.split(".")
        accessor = type(getattr(model.read_file(sources[side]), engine))
        monkeypatch.setattr(accessor, method, _fail_with(error))
        argv, _ = _command(side, verb, sources[side], tmp_path)

        rc = main(argv)

        err = capsys.readouterr().err
        assert_one_line_error(rc, err)
        assert err == "error: no such name\n"

    def test_an_existing_output_is_refused_before_the_input_is_read(
        self, side, verb, tmp_path, capsys
    ):
        """Without `--overwrite` the output stays, and a wrong input path is not reached.

        Args:
            side: `"raster"` or `"mesh"`.
            verb: The verb to run.
            tmp_path: Directory to write into.
            capsys: Captures stderr.
        """
        argv, output = _command(side, verb, str(tmp_path / "missing"), tmp_path)
        with open(output, "w", encoding="utf-8") as handle:
            handle.write("kept")

        rc = main(argv)

        err = capsys.readouterr().err
        assert_one_line_error(rc, err)
        assert "already exists; pass --overwrite" in err
        with open(output, encoding="utf-8") as handle:
            assert handle.read() == "kept"


@pytest.mark.parametrize(
    "side, verb",
    [
        pytest.param(
            *case.values,
            id=case.id,
            marks=[pytest.mark.plot] if case.id == "mesh-contour" else [],
        )
        for case in _EACH_VERB_ON_EACH_SIDE
    ],
)
def test_the_verb_writes_its_output_and_says_so(side, verb, sources, tmp_path, capsys):
    """The verb runs on its required arguments alone, and overwrites on request.

    Args:
        side: `"raster"` or `"mesh"`.
        verb: The verb to run.
        sources: The input files.
        tmp_path: Directory to write into.
        capsys: Captures stdout.
    """
    argv, output = _command(side, verb, sources[side], tmp_path)
    assert main(argv) == 0
    assert capsys.readouterr().out.startswith(f"wrote {output}")
    assert main([*argv, "--overwrite"]) == 0


class TestArgument:
    """`Argument`: one flag and the engine keyword behind it."""

    def test_the_value_is_read_from_the_name_argparse_gives_it(self):
        """A dashed flag is read from the underscored attribute."""
        args = type("Args", (), {"max_distance": 2.0})()
        assert Argument("--max-distance").read(args) == 2.0

    def test_a_value_is_converted_for_the_engine(self):
        """`convert` runs on the parsed value."""
        args = type("Args", (), {"levels": [4.0]})()
        assert Argument("--levels", convert=_contour_levels).read(args) == 4

    @pytest.mark.parametrize(
        "levels, expected",
        [(None, None), ([4.0], 4), ([5.0, 10.0], [5.0, 10.0])],
        ids=["left-out", "count", "levels"],
    )
    def test_contour_levels(self, levels, expected):
        """One number is a count of levels, and several are the levels.

        Args:
            levels: The parsed `--levels`.
            expected: What the engine receives.
        """
        assert _contour_levels(levels) == expected
