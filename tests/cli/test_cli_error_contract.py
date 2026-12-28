"""The CLI's one-line-error contract, asserted over every leaf verb rather than three modules.

`src/pyramids/cli.py:220-240` is the single place the contract is implemented: a tuple of expected
user-error types prints `error: {exc}` and exits 1 (`:231`), and anything else falls to the bare
`except Exception` and prints `error: unexpected failure: {exc}` (`:239`). Those two are the only
lines in `src/pyramids/` that print a stream-leading `error: `, so the *prefix* cannot regress from
a verb: 6 of the 38 `cli*.py` modules write stderr at all, and the closest any of them comes is
`cli_dataset.py:170`'s indented `  error: {err}`, which cannot start the stream. A traceback cannot
leak at all unless `PYRAMIDS_DEBUG` re-raises.

What a verb can regress is which branch it lands in. Raising a type outside the tuple at `:221-227`
degrades a perfectly ordinary user error into `error: unexpected failure: ...`, which reads to the
user as an internal bug.

Counted on `origin/main`, against 46 `tests/cli/test_*.py` modules, and stating the predicate
because the figure swings with it: 10 modules assert the `error: ` prefix itself (3 of them through
a module-level helper -- the same four assertions in the same order, of which only the last is
byte-identical across the three; the names and three of the four messages had drifted, and
`assert_one_line_error` now holds the merged form), leaving
36 silent and carrying 1450 collected tests; widening the predicate to any part of the contract --
the prefix, `"Traceback" not in`, or `"unexpected failure" not in` -- brings it to 19 and 27. Nine of
the ten `test_cli_ugrid*` (mesh) modules are in the silent set either way.

This drives every leaf verb that takes a single positional with a path that does not exist -- the
one user error every such verb shares -- and requires each to land in the handled branch. The two
acceptable outcomes are spelled out in `_classify`; `unexpected failure`, a traceback, and an
escaping exception are all failures.

A second table does the same for the other error those verbs share: a name or an index that is not in the
input (#2084). Each verb gets inputs that exist and one wrong token. The error has to quote the token, which is
what shows that the token was the cause and not something else in the command.
"""

from __future__ import annotations

import contextlib
import io
from argparse import Action, ArgumentParser

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point, box

from pyramids import cli
from pyramids._cli_shared import HELP_VAR, HELP_VAR_OVER_TIME
from pyramids.base._reductions import COUNTING_REDUCERS, REDUCERS
from pyramids.base.georeference import GeoReference
from pyramids.cli import _build_parser, main
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from pyramids.netcdf import ExtraDimensions, NetCDFBase
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.dataset import TIME_CALENDAR_ATTR, TIME_UNITS_ATTR
from tests.cli.conftest import assert_one_line_error

pytestmark = pytest.mark.core

_PARSER = _build_parser()


@pytest.fixture(autouse=True)
def one_parser(monkeypatch):
    """Let `main` reuse one parser. Building it takes longer than most of the cases below.

    Args:
        monkeypatch: Restores the real builder.
    """
    monkeypatch.setattr(cli, "_build_parser", lambda: _PARSER)


_MISSING = "no_such_input_file_xyz.tif"

# Measured when this landed: 98 leaf verbs take a single positional, 64 of which reach their
# handler on a bare path (the rest need a mandatory option, so argparse rejects the argv first).
# The floor guards against a parser-walk change silently emptying the table. The 8 of margin is
# NOT for a verb gaining a mandatory option -- the filter counts actions with no `option_strings`,
# so a required option leaves `len(positionals) == 1` and the verb stays in the table. It is for a
# verb gaining a second positional, or being removed outright.
_MINIMUM_TABLE_SIZE = 90
_MINIMUM_VERBS_REACHING_THEIR_HANDLER = 60


def _leaf_verbs(parser: ArgumentParser, prefix: tuple[str, ...] = ()) -> list[tuple]:
    """Walk the parser tree and return `(argv_prefix, parser)` for every leaf subcommand."""
    subparsers = [
        action
        for action in parser._actions
        if getattr(action, "choices", None) and hasattr(action, "_name_parser_map")
    ]
    if not subparsers:
        return [(prefix, parser)]
    found = []
    for action in subparsers:
        for name, child in action.choices.items():
            found.extend(_leaf_verbs(child, prefix + (name,)))
    return found


def _single_positional_verbs() -> list[tuple[str, list[str], bool]]:
    """Return `(label, argv, reaches_handler)` per leaf verb taking exactly one positional.

    `reaches_handler` is decided statically, so the size guard below can floor the number of
    verbs that genuinely exercise `cli.py:220-240` without re-running any of them. argparse lets
    the argv through only when the verb has no *required* option and its positional is not
    constrained to a `choices` set. Verified exact against the real outcomes: 64 verbs satisfy
    the predicate and the same 64 reach their handler, as identical sets -- the one verb the
    coarser "no required option" test gets wrong is `completion`, whose positional is
    `{bash,zsh,fish}`.
    """
    verbs = []
    for prefix, leaf in _leaf_verbs(_PARSER):
        positionals = [
            action
            for action in leaf._actions
            if not action.option_strings and action.dest != "help"
        ]
        if len(positionals) != 1:
            continue
        needs_an_option = any(
            action.option_strings and getattr(action, "required", False)
            for action in leaf._actions
        )
        reaches_handler = not needs_an_option and positionals[0].choices is None
        verbs.append((" ".join(prefix), [*prefix, _MISSING], reaches_handler))
    return verbs


def _classify(argv: list[str]) -> tuple[str, str]:
    """Run `main(argv)` with stdio captured and classify the outcome.

    Returns:
        tuple[str, str]: `(outcome, stderr)`, where outcome is `handled` (exit 1 with a clean
            `error: ` line), `rejected` (argparse exited 2 before the handler ran),
            `unexpected-failure`, `raised: <Type>`, or `rc=<n>`.
    """
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = main(argv)
    except SystemExit as exc:
        code = exc.code
    except BaseException as exc:  # noqa: BLE001
        return f"raised: {type(exc).__name__}", err.getvalue()
    text = err.getvalue()
    if "unexpected failure" in text:
        outcome = "unexpected-failure"
    elif code == 2:
        outcome = "rejected"
    elif code == 1 and text.startswith("error: ") and "Traceback" not in text:
        outcome = "handled"
    else:
        outcome = f"rc={code}"
    return outcome, text


# Built once at import: the parametrize table and the size guard below both read it, and
# recomputing it per test would walk the whole parser tree again.
_VERB_TABLE = _single_positional_verbs()
_VERB_PARAMS = [(label, argv) for label, argv, _ in _VERB_TABLE]
_VERBS_REACHING_THEIR_HANDLER = [label for label, _, reaches in _VERB_TABLE if reaches]


@pytest.mark.parametrize(
    "label, argv",
    _VERB_PARAMS,
    ids=[label.replace(" ", "-") for label, _ in _VERB_PARAMS],
)
def test_a_missing_input_is_a_handled_user_error(label, argv):
    """Every leaf verb must report a missing input as a handled error, not an internal bug.

    Args:
        label: The space-joined verb path, used as the parametrize id.
        argv: The full argv driving that verb with a nonexistent path.

    Test scenario:
        A path that does not exist is the one user error every path-taking verb shares. The verb
        must either exit 1 with a clean `error: ` line, or be rejected by argparse at exit 2
        before its handler runs. Landing in `cli.py:239`'s `unexpected failure` branch means the
        verb raised a type outside the expected tuple at `:221-227`.
    """
    outcome, stderr = _classify(argv)
    assert outcome in {"handled", "rejected"}, (
        f"`pyramids {label} <missing path>` produced {outcome!r}, not a handled user error. "
        f"stderr: {stderr.strip()[:300]!r}. Either raise one of the types cli.py:221-227 catches, "
        f"or add the new type to that tuple."
    )


def test_the_verb_table_covers_the_cli_surface():
    """The parametrized table must actually hold verbs, or the guard above passes vacuously.

    Test scenario:
        A refactor of the parser tree that breaks `_leaf_verbs`, or of the positional filter,
        would silently collapse the table to nothing and leave the contract unasserted -- which
        is the failure mode this whole module exists to fix. 98 leaf verbs took a single
        positional when this landed.

        Asserted on the table's *size* rather than by re-classifying every verb: each entry is
        already driven by its own parametrized case above, so re-driving all 98 here cost 13.08s
        against 0.37s for the next-slowest test in the module -- about half its runtime, paid in
        every one of the seven release-gating wheel jobs, concentrated in one test item under
        their `--timeout=60` per-test cap and not relieved by `--dist loadfile`, which puts the
        whole module on a single worker.

        Size alone is not enough, so the verbs that reach their handler are floored too: a verb
        that gains a required option stays in the table and its case still passes as `rejected`,
        while no longer exercising the contract. That count is decided statically.
    """
    assert len(_VERB_TABLE) >= _MINIMUM_TABLE_SIZE, (
        f"the verb table holds only {len(_VERB_TABLE)} entries, below the floor of "
        f"{_MINIMUM_TABLE_SIZE} measured when this landed (98). Either the parser walk in "
        f"`_leaf_verbs` has stopped descending, or the single-positional filter has stopped "
        f"matching: {sorted(label for label, _, _ in _VERB_TABLE)}"
    )
    reaching = len(_VERBS_REACHING_THEIR_HANDLER)
    assert reaching >= _MINIMUM_VERBS_REACHING_THEIR_HANDLER, (
        f"only {reaching} of {len(_VERB_TABLE)} verbs still reach their handler on a bare path, "
        f"below the floor of {_MINIMUM_VERBS_REACHING_THEIR_HANDLER} (64 measured when this "
        f"landed). The table size alone cannot catch this: a verb that gains a required option, "
        f"or whose positional gains a `choices` set, is still in the table but argparse now "
        f"rejects the argv at exit 2 before `cli.py:220-240` runs -- so it stops exercising the "
        f"contract while the parametrized case still passes as `rejected`."
    )


_WRONG_NAME = "no_such_name"
_WRONG_INDEX = "999"

# 276 when this landed. The margin is for verbs that are removed.
_MINIMUM_LOOKUP_VERBS = 260

# Options whose value is looked up in the input. A verb is driven through the first one it has, so the ones that
# say more about the verb come before `--var` and `--layer`, which most verbs of a group share.
_NAME_FLAGS = (
    *("--concat-dims", "--index-col", "--value-column", "--groupby", "--group"),
    *("--column", "--by", "--values", "--old", "--names", "--vars", "--variables"),
    *("--index", "--label", "--map", "--coord", "--step", "--count", "--width"),
    *("--dims", "--dim", "--time", "--cond", "--u", "--x", "--var", "--layer"),
)
_INDEX_FLAGS = (
    *("--overview-index", "--source-band", "--reference-band", "--element"),
    *("--indices", "--index", "--time-index", "--u-bands", "--u-band"),
    *("--bands", "--band"),
)
_NAME_POSITIONALS = ("variable", "key", "name")

_NO_NETWORK = "reads from a service, so it fails on the connection first"
_NO_BACKEND = "asks for the lazy backend before it looks at the name"
_NEW_NAME = "the option names something to create"
_HOW_MANY = "the option is a count"
_ANSWERS = "answers that there is no such thing, and exits 0"
_LAYERS = "a column of the mesh without that layer becomes a gap, which is not an error"
_OLD_NAME = (
    "prints a deprecation warning first, and the verb that replaced it is driven"
)

# Verbs that have one of the options above and are not driven, with the reason.
_NOT_DRIVEN = {
    "raster create": _HOW_MANY,
    "raster create-empty": _HOW_MANY,
    "raster empty-like": _HOW_MANY,
    "nc vars set-var": _NEW_NAME,
    "nc advanced expand-dims": _NEW_NAME,
    "nc inspect dim-values": _ANSWERS,
    "nc inspect time-values": _ANSWERS,
    "mesh inspect dim-values": _ANSWERS,
    "collection export file": "GeoTIFF output has every band, as the help says",
    "mesh select isel-layer": _LAYERS,
    "mesh select clip-values": _OLD_NAME,
    "vector warp": _OLD_NAME,
    "vector import vectortileserver": _NO_NETWORK,
    "collection import stac": _NO_NETWORK,
    "nc import open-mf": _NO_BACKEND,
    "nc export combine-kerchunk": _NO_BACKEND,
}

# Verbs that take a wrong index for a right one. `MeshDataset.drop_isel` wraps an index at the number of steps, so
# 999 drops step 0 of 3. The case turns red once that is fixed, and the entry goes.
_ACCEPTS_A_WRONG_INDEX = {"mesh advanced drop-isel"}

# Verbs that ask for the plotting extra before they look at the band.
_NEEDS_PLOTTING = {
    "raster export image",
    "raster plot-histogram",
    "raster plot-vector-field",
}

# Verbs that take a second name or index, which fails in a place of its own: a name out of a fixed list the library
# holds, or an index before the first one.
_ALSO_DRIVEN = {
    "raster export image": ("--cmap", _WRONG_NAME),
    "vector overlay dissolve": ("--aggfunc", _WRONG_NAME),
    "collection analytics rolling": ("--how", _WRONG_NAME),
    "raster export polygons": ("--band", "-7"),
    "raster extract": ("--band", "-7"),
    "raster advanced read-overview-array": ("--overview-index", "-7"),
}

# The input of each group, then the positionals and the verbs that need another one. `fetch` and `stac` are left
# out as groups: they read from a service, so a wrong name fails on the connection first.
_SOURCES = {
    "raster": "{raster}",
    "vector": "{polygons}",
    "nc": "{cube}",
    "mesh": "{mesh}",
    "collection": "{stack}",
    "process": "{raster}",
}
_POSITIONALS = {
    "csv": "{table}",
    "table": "{table}",
    "zones": "{polygons}",
    "vector": "{points}",
    "raster": "{raster}",
    **dict.fromkeys(("x", "y", "z"), "0"),
}
_SOURCE_OF_VERB = {
    "nc import dataframe": "{table}",
    "raster rasterize": "{polygons}",
    "vector tess interpolate-to-raster": "{points}",
    "vector tess quadtree": "{points}",
    "vector tess voronoi": "{points}",
}
_SUFFIXES = {"raster": ".tif", "nc": ".nc", "mesh": ".nc", "vector": ".geojson"}
_OUTPUTS = {"output", "dst", "out", "output_dir"}

# A valid value for each option that a driven verb requires, and what single verbs need on top.
_REQUIRED = {
    **dict.fromkeys(("--var", "--u", "--v"), ["v"]),
    **dict.fromkeys(("--mask", "--other", "--right", "--geometry"), ["{polygons}"]),
    **dict.fromkeys(("--inputs", "--paths"), ["{cube}", "{cube}"]),
    **dict.fromkeys(("--bbox", "--rect", "--bounds"), ["1", "1", "3", "3"]),
    "--calendar": ["noleap"],
    "--dim": ["time"],
    "--window": ["3"],
    "--coords": ["0", "0", "1", "1"],
    "--like": ["{raster}"],
    "--line": ["0,0;4,4"],
    "--n": ["5"],
    "--p0": ["1", "1"],
    "--features": ["{points}"],
    "--raster": ["{raster}"],
    "--source": ["{cube}"],
    "--target": ["{cube}"],
    "--times": ["0", "1"],
    "--v-bands": ["0", "1"],
    "--weights": ["area"],
}
_EXTRA = {
    **dict.fromkeys(
        ("raster import dataframe", "raster import point-arrays", "vector import xyz"),
        ["--y", "y"],
    ),
    "mesh export regrid": ["--target", "{mesh}"],
    "raster add-band": ["--source", "{raster}"],
    "raster rasterize": ["--cell-size", "1"],
}


def _is_a_lookup(action: Action) -> bool:
    """Return whether `action` takes a name or an index that the input has to contain."""
    flag = action.option_strings[0] if action.option_strings else None
    if action.choices is not None or action.nargs == 0:
        found = False
    elif flag is None:
        found = action.dest in _NAME_POSITIONALS
    elif action.type is None:
        found = flag in _NAME_FLAGS
    else:
        found = action.type is int and flag in _INDEX_FLAGS
    return found


def _rank(action: Action) -> int:
    """Return the place of `action` among the options that a verb can be driven through."""
    order = [*_NAME_POSITIONALS, *_INDEX_FLAGS, *_NAME_FLAGS]
    return order.index(
        action.option_strings[0] if action.option_strings else action.dest
    )


def _wrong_value(action: Action) -> list[str]:
    """Return a value of the right form that names nothing in the input."""
    if action.type is int and action.nargs == "+":
        value = [_WRONG_INDEX, _WRONG_INDEX]
    elif action.type is int:
        value = [_WRONG_INDEX]
    elif "=" in str(action.metavar):
        value = [f"{_WRONG_NAME}=1"]
    elif "--cond" in action.option_strings:
        value = [f"{_WRONG_NAME} > 1"]
    else:
        value = [_WRONG_NAME]
    return value


def _valid_value(action: Action) -> list[str]:
    """Return a value that `action` accepts."""
    count = action.nargs if isinstance(action.nargs, int) else 1
    if action.choices is not None:
        value = [str(next(iter(action.choices)))]
    elif action.option_strings and action.option_strings[0] in _REQUIRED:
        value = _REQUIRED[action.option_strings[0]]
    else:
        value = ["1"] * count
    return value


def _positional_value(verb: str, action: Action, has_driver: bool) -> str:
    """Return the input or output path that `verb` takes as the positional `action`."""
    group = verb.split()[0]
    if action.dest in _OUTPUTS:
        suffix = ".geojson" if has_driver else _SUFFIXES.get(group, "")
        value = "{out}" + suffix
    elif action.dest in _POSITIONALS:
        value = _POSITIONALS[action.dest]
    else:
        value = _SOURCE_OF_VERB.get(verb, _SOURCES[group])
    return value


def _argv_with_a_wrong_token(verb: str, leaf: ArgumentParser, wrong: Action) -> list:
    """Return the argv that drives `verb` with valid inputs and one wrong token, at `wrong`."""
    actions = [action for action in leaf._actions if action.dest != "help"]
    has_driver = any("--driver" in action.option_strings for action in actions)
    satisfied = {
        id(member)
        for group in leaf._mutually_exclusive_groups
        if wrong in group._group_actions
        for member in group._group_actions
    }
    first_of_group = {
        id(group._group_actions[0])
        for group in leaf._mutually_exclusive_groups
        if group.required
    }
    positionals, options = [], [*_EXTRA.get(verb, [])]
    for action in actions:
        if action is wrong:
            options += [*action.option_strings[:1], *_wrong_value(action)]
        elif not action.option_strings:
            positionals.append(_positional_value(verb, action, has_driver))
        elif action.option_strings[0] in options or id(action) in satisfied:
            continue
        elif action.required or id(action) in first_of_group:
            options += [action.option_strings[0], *_valid_value(action)]
    if not wrong.option_strings:
        place = [a for a in actions if not a.option_strings].index(wrong)
        positionals.insert(place, options.pop(options.index(_WRONG_NAME)))
    return [*verb.split(), *positionals, *options]


def _verbs_with_a_lookup() -> dict[str, list[str]]:
    """Map each verb that looks up a name or an index to an argv in which that one is wrong."""
    table = {}
    for prefix, leaf in _leaf_verbs(_PARSER):
        verb = " ".join(prefix)
        lookups = sorted(filter(_is_a_lookup, leaf._actions), key=_rank)
        if lookups and prefix[0] in _SOURCES:
            table[verb] = _argv_with_a_wrong_token(verb, leaf, lookups[0])
    return table


_LOOKUP_TABLE = _verbs_with_a_lookup()


def _marks(verb: str) -> list[pytest.MarkDecorator]:
    """Return the markers of the case that drives `verb`."""
    marks = []
    if verb in _NEEDS_PLOTTING:
        marks.append(pytest.mark.plot)
    if verb in _ACCEPTS_A_WRONG_INDEX:
        marks.append(pytest.mark.xfail(strict=True, reason="takes a wrong index"))
    return marks


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> dict[str, str]:
    """Write one small valid input per kind and return their paths by name.

    Args:
        tmp_path_factory: Makes the directory they share. No case changes them, because each one fails.
    """
    folder = tmp_path_factory.mktemp("contract")
    grid = GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326)
    paths = {
        "raster": folder / "raster.tif",
        "polygons": folder / "polygons.geojson",
        "points": folder / "points.geojson",
        "cube": folder / "cube.nc",
        "cube_pair": folder / "cube_pair.nc",
        "mesh": folder / "mesh.nc",
        "mesh_pair": folder / "mesh_pair.nc",
        "table": folder / "table.csv",
    }
    bands = np.arange(192, dtype="float32").reshape(3, 8, 8)
    Dataset.from_array(bands, geo_ref=grid).io.to_file(paths["raster"])
    raster = Dataset.read_file(paths["raster"], read_only=False)
    raster.io.create_overviews(overview_levels=[2])
    raster.close()
    for step in range(3):
        name = folder / f"step{step}.tif"
        Dataset.from_array(bands[step], geo_ref=grid).io.to_file(name)
    for name, geometry in {
        "polygons": [box(0, 0, 3, 3), box(4, 4, 7, 7)],
        "points": [Point(1, 1), Point(4, 1), Point(1, 4), Point(4, 5)],
    }.items():
        frame = gpd.GeoDataFrame(
            {"value": np.arange(len(geometry), dtype=float)},
            geometry=geometry,
            crs="EPSG:4326",
        )
        FeatureCollection(frame).to_file(paths[name])
    cubes = [
        NetCDFBase.from_array(
            bands.astype("float64"),
            geo_ref=grid,
            variable_name=variable,
            no_data_value=-9999.0,
            dims=ExtraDimensions(name="time", values=[0.0, 6.0, 12.0]),
        )
        for variable in ("v", "w")
    ]
    cubes[0].io.to_file(paths["cube"])
    NetCDFBase.merge(cubes).io.to_file(paths["cube_pair"])
    for name, variables in {"mesh": ["v"], "mesh_pair": ["v", "w"]}.items():
        mesh = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
            data={v: np.arange(6, dtype="float64").reshape(3, 2) for v in variables},
            data_locations=dict.fromkeys(variables, "face"),
        )
        for variable in variables:
            mesh[variable].dimensions = ("time", "mesh2d_nFaces")
            mesh[variable].attributes = {
                **mesh[variable].attributes,
                "time_values": list(np.arange("2000-01-01", 3, dtype="M8[D]")),
                TIME_UNITS_ATTR: "days since 2000-01-01",
                TIME_CALENDAR_ATTR: "standard",
            }
        mesh.io.to_file(paths[name])
    paths["table"].write_text("x,y,value\n0,0,1\n1,0,2\n0,1,3\n", encoding="utf-8")
    return {
        "stack": str(folder / "step*.tif"),
        **{name: str(path) for name, path in paths.items()},
    }


@pytest.mark.parametrize(
    "verb",
    [
        pytest.param(verb, id=verb.replace(" ", "-"), marks=_marks(verb))
        for verb in _LOOKUP_TABLE
        if verb not in _NOT_DRIVEN
    ],
)
def test_a_wrong_name_or_index_is_a_handled_user_error(verb, inputs, tmp_path):
    """A name or an index that is not in the input ends in one error line that quotes it.

    Args:
        verb: The command path.
        inputs: Paths of the valid inputs.
        tmp_path: Directory for the output.
    """
    argv = [
        token.format(**inputs, out=tmp_path / "out") for token in _LOOKUP_TABLE[verb]
    ]
    outcome, stderr = _classify(argv)
    assert outcome == "handled", (
        f"`pyramids {' '.join(_LOOKUP_TABLE[verb])}` ended as {outcome!r}: "
        f"{stderr.strip()[:300]!r}. If a `KeyError` or `IndexError` from the library reached "
        f"`main`, wrap the call in `map_lookup_errors`."
    )
    quoted = _WRONG_NAME if _WRONG_NAME in " ".join(argv) else _WRONG_INDEX
    assert quoted in stderr, (
        f"`pyramids {' '.join(_LOOKUP_TABLE[verb])}` failed for another reason than the wrong "
        f"token, or does not say which token was wrong: {stderr.strip()[:300]!r}"
    )


@pytest.mark.parametrize(
    "verb",
    [
        pytest.param(verb, id=verb.replace(" ", "-"), marks=_marks(verb))
        for verb in _ALSO_DRIVEN
    ],
)
def test_the_other_name_of_a_verb_is_checked_too(verb, inputs, tmp_path):
    """These six options ended in `unexpected failure`, or in an error that did not quote the token.

    Args:
        verb: The command path.
        inputs: Paths of the valid inputs.
        tmp_path: Directory for the output.
    """
    flag, token = _ALSO_DRIVEN[verb]
    leaf = dict((" ".join(path), leaf) for path, leaf in _leaf_verbs(_PARSER))[verb]
    wrong = next(a for a in leaf._actions if flag in a.option_strings)
    argv = _argv_with_a_wrong_token(verb, leaf, wrong)
    argv[argv.index(flag) + 1] = token
    argv = [part.format(**inputs, out=tmp_path / "out") for part in argv]
    outcome, stderr = _classify(argv)
    assert (outcome, token in stderr) == ("handled", True), stderr.strip()[:300]


def test_the_band_after_the_last_one_is_refused(inputs, capsys):
    """A raster with three bands has no band 3, though it is the third.

    Args:
        inputs: Paths of the valid inputs.
        capsys: Captures stderr.
    """
    argv = ["raster", "advanced", "blocks", inputs["raster"], "--band"]
    assert main([*argv, "2"]) == 0
    assert main([*argv, "3"]) == 1
    expected = "error: band 3 is out of range for a 3-band raster\n"
    assert capsys.readouterr().err == expected


@pytest.mark.parametrize(
    "how", sorted((REDUCERS.keys() | COUNTING_REDUCERS) - {"quantile"})
)
def test_rolling_takes_every_statistic_the_library_computes(how, inputs, tmp_path):
    """The check of `--how` must not refuse a statistic that works.

    Args:
        how: The statistic.
        inputs: Paths of the valid inputs.
        tmp_path: Directory for the output.
    """
    argv = ["collection", "analytics", "rolling", inputs["stack"], str(tmp_path / "o")]
    assert main([*argv, "--window", "2", "--how", how]) == 0


def test_a_layer_without_geometry_is_not_blamed_on_aggfunc(inputs, tmp_path, capsys):
    """geopandas raises the same type for this as pandas does for an unknown function.

    Args:
        inputs: Paths of the valid inputs.
        tmp_path: Directory for the output.
        capsys: Captures stderr.
    """
    output = str(tmp_path / "o.geojson")
    argv = ["vector", "overlay", "dissolve", inputs["table"], output, "--by", "value"]
    rc = main(argv)
    err = capsys.readouterr().err
    assert_one_line_error(rc, err)
    assert "--aggfunc" not in err


def test_a_statistic_that_needs_another_option_is_not_offered(inputs, tmp_path, capsys):
    """`rolling` has no flag for the level of a quantile, so it does not list `quantile`.

    Args:
        inputs: Paths of the valid inputs.
        tmp_path: Directory for the output.
        capsys: Captures stderr.
    """
    argv = ["collection", "analytics", "rolling", inputs["stack"], str(tmp_path / "o")]
    assert main([*argv, "--window", "2", "--how", "quantile"]) == 1
    listed, _, given = capsys.readouterr().err.partition(", got ")
    assert "'median'" in listed
    assert "quantile" not in listed
    assert given == "'quantile'\n"


def _verbs_whose_var_reads(sentence: str) -> dict[str, list]:
    """Map each verb that documents `--var` with `sentence` to an argv that leaves it out."""
    found = {}
    for prefix, leaf in _leaf_verbs(_PARSER):
        for action in leaf._actions:
            if "--var" in action.option_strings and action.help == sentence:
                verb = " ".join(prefix)
                argv = _argv_with_a_wrong_token(verb, leaf, action)
                at = argv.index("--var")
                found[verb] = argv[:at] + argv[at + 2 :]
    return found


@pytest.mark.parametrize(
    "sentence, refuses", [(HELP_VAR, True), (HELP_VAR_OVER_TIME, False)]
)
def test_the_help_of_var_says_what_happens_without_it(
    sentence, refuses, inputs, tmp_path
):
    """On a file with the variables `v` and `w`, a verb asks for `--var` exactly when its help says so.

    Five sentences used to describe this, and on 18 verbs they described something else than what happened.

    Args:
        sentence: The help text.
        refuses: Whether the verb must ask for a variable.
        inputs: Paths of the valid inputs.
        tmp_path: Directory for the outputs.
    """
    pairs = {**inputs, "mesh": inputs["mesh_pair"], "cube": inputs["cube_pair"]}
    verbs = _verbs_whose_var_reads(sentence)
    assert len(verbs) >= 10
    wrong = {}
    for number, (verb, argv) in enumerate(verbs.items()):
        out = tmp_path / f"out{number}"
        outcome, stderr = _classify([part.format(**pairs, out=out) for part in argv])
        if ("'w'" in stderr) != refuses or (outcome == "rc=0") == refuses:
            wrong[verb] = (outcome, stderr.strip()[-200:])
    assert not wrong


def test_the_lookup_table_covers_the_cli_surface():
    """The table holds verbs of every group, and no exception outlives its verb.

    A change to the parser walk or to the option names would otherwise empty the table without a failure.
    """
    driven = [verb for verb in _LOOKUP_TABLE if verb not in _NOT_DRIVEN]
    assert len(driven) >= _MINIMUM_LOOKUP_VERBS, (
        f"only {len(driven)} verbs are driven with a wrong name or index, below the floor of "
        f"{_MINIMUM_LOOKUP_VERBS}"
    )
    assert {verb.split()[0] for verb in driven} == set(_SOURCES)
    exceptions = {
        *_NOT_DRIVEN,
        *_ACCEPTS_A_WRONG_INDEX,
        *_NEEDS_PLOTTING,
    }
    stale = exceptions - set(_LOOKUP_TABLE)
    assert not stale, f"these verbs are gone or look nothing up any more: {stale}"
