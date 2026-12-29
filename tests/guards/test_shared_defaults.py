"""Guard: four defaults that many layers offer are each declared once (#2114).

The significance level of `mann_kendall`, the period of `harmonic`, and the azimuth and altitude of `hillshade` are
the default of a kernel, of the engines and facades above it, of the CLI verbs and of the processing tools. Each of
them used to write the number out, so a change in one place left the others behind, and no behavioural test noticed.

One check reads the source for a number that is written out again. The others start Python with four different
defaults in the two home modules, and look at what every layer then offers.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import pyramids

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "pyramids"

# Parameter -> the module that declares its default, and the constant.
_HOMES = {
    "alpha": ("pyramids.base._timeseries", "DEFAULT_MANN_KENDALL_ALPHA"),
    "period": ("pyramids.base._timeseries", "DEFAULT_HARMONIC_PERIOD"),
    "azimuth": ("pyramids.base._terrain", "DEFAULT_HILLSHADE_AZIMUTH"),
    "altitude": ("pyramids.base._terrain", "DEFAULT_HILLSHADE_ALTITUDE"),
}

# Runs in a new interpreter, because a default is read once, when its module is imported. It edits the source of the
# home modules while they load, and prints `[parameter, layer, where, default, text]` for each default it then finds.
# `text` is the help of a flag, or the docstring of a function that documents the parameter.
_CENSUS = """
import inspect, json, sys
from importlib.machinery import SourceFileLoader

edits = json.loads(sys.argv[1])
names = set(json.loads(sys.argv[2]))
read_code = SourceFileLoader.get_code

def edited_code(self, module):
    if module not in edits:
        return read_code(self, module)
    source = self.get_source(module)
    for old, new in edits[module]:
        assert source.count(old) == 1, f"{module} should contain {old!r} once"
        source = source.replace(old, new)
    return compile(source, self.path, "exec", dont_inherit=True)

SourceFileLoader.get_code = edited_code

from pyramids import cli
from pyramids._cli_config import _iter_subparsers
from pyramids.processing.registry import catalog

found = []
for module in [m for name, m in sorted(sys.modules.items()) if name.startswith("pyramids.")]:
    own = [o for o in vars(module).values() if getattr(o, "__module__", None) == module.__name__]
    members = [m for o in own if inspect.isclass(o) for m in vars(o).values()]
    for function in filter(inspect.isfunction, own + members):
        for parameter in inspect.signature(function).parameters.values():
            if parameter.name in names and isinstance(parameter.default, float):
                text = inspect.getdoc(function) or ""
                text = text if f"\\n    {parameter.name}: " in text else None
                where = f"{module.__name__}.{function.__qualname__}"
                found.append([parameter.name, "python", where, parameter.default, text])

cli.load_plugin_commands = lambda sub: None
for path, verb in _iter_subparsers(cli._build_parser()):
    for action in verb._actions:
        if action.dest in names and isinstance(action.default, float):
            found.append([action.dest, "cli", " ".join(path), action.default, action.help])

for tool in catalog().values():
    for parameter in tool.parameters:
        if parameter.name in names and isinstance(parameter.default, float):
            found.append([parameter.name, "tool", tool.name, parameter.default, None])

print(json.dumps(found))
"""


def _default(parameter: str) -> float:
    """Return the shared default of `parameter`, read from its home."""
    home, constant = _HOMES[parameter]
    return getattr(importlib.import_module(home), constant)


def _changed(parameter: str) -> float:
    """Return the different default that the census gives `parameter`."""
    return _default(parameter) + 1.0


@pytest.fixture(scope="module")
def census() -> list[tuple[str, str, str, float, str | None]]:
    """List what every layer offers once the four defaults differ, as `(parameter, layer, where, default, text)`."""
    edits: dict[str, list[tuple[str, str]]] = {}
    for parameter, (home, constant) in _HOMES.items():
        declaration = f"\n{constant} = {_default(parameter)!r}\n"
        edits.setdefault(home, []).append(
            (declaration, f"\n{constant} = {_changed(parameter)!r}\n")
        )
    completed = subprocess.run(
        [sys.executable, "-c", _CENSUS, json.dumps(edits), json.dumps(list(_HOMES))],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(pyramids.__file__).parents[1]),
            "MPLBACKEND": "Agg",
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    return [tuple(row) for row in json.loads(completed.stdout.splitlines()[-1])]


def _bindings(tree: ast.Module) -> Iterator[tuple[str, ast.AST]]:
    """Yield `(name, value)` for each default, assignment, keyword and named argument in `tree`.

    A call whose first argument is a string binds the rest of its arguments to that name, which is how a CLI flag
    (`"--alpha"`) and a processing parameter (`"azimuth"`) are declared.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.arguments):
            positional = [*node.posonlyargs, *node.args]
            optional = positional[len(positional) - len(node.defaults) :]
            pairs = [
                *zip(optional, node.defaults),
                *zip(node.kwonlyargs, node.kw_defaults),
            ]
            yield from ((argument.arg, value) for argument, value in pairs if value)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            yield from ((ast.unparse(target), node.value) for target in targets)
        elif isinstance(node, ast.keyword) and node.arg:
            yield node.arg, node.value
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            name = node.args[0].value.lstrip("-")
            yield from ((name, part) for part in [*node.args[1:], *node.keywords])


def _written_out(source: str) -> list[tuple[str, int]]:
    """Return `(parameter, line)` for each shared default that `source` writes out as a number."""
    return sorted(
        {
            (name, leaf.lineno)
            for name, value in _bindings(ast.parse(source))
            if name in _HOMES
            for leaf in ast.walk(value)
            if isinstance(leaf, ast.Constant) and leaf.value == _default(name)
        }
    )


def test_no_layer_writes_a_shared_default_out():
    """A module that offers one of the four defaults imports the constant."""
    offenders = [
        f"{path.relative_to(_REPO).as_posix()}:{line} ({name})"
        for path in sorted(_SRC.rglob("*.py"))
        for name, line in _written_out(path.read_text(encoding="utf-8"))
    ]
    homes = {name: f"{home}.{constant}" for name, (home, constant) in _HOMES.items()}
    assert not offenders, (
        f"these lines write a shared default out as a number: {offenders}. Import it from its home "
        f"instead: {homes}"
    )


@pytest.mark.parametrize(
    "source",
    [
        "def f(x, alpha: float = VALUE): ...",
        "def f(x, *, alpha=VALUE): ...",
        "class C:\n    alpha: float = VALUE",
        "alpha = VALUE",
        "run(data, alpha=VALUE)",
        'parser.add_argument("--alpha", type=float, default=VALUE)',
        'Argument("--alpha", options={"type": float, "default": VALUE})',
        'Parameter("alpha", "Float", VALUE, True, "Significance level.")',
    ],
    ids=[
        "positional",
        "keyword-only",
        "field",
        "assignment",
        "call",
        "flag",
        "flag-options",
        "tool",
    ],
)
def test_each_way_of_writing_a_default_out_is_found(source):
    """The scan sees every form in which a layer can declare a default.

    Args:
        source: One declaration that repeats the significance level, written as `VALUE` here.
    """
    source = source.replace("VALUE", repr(_default("alpha")))
    assert [name for name, _ in _written_out(source)] == ["alpha"]


def test_the_scan_leaves_other_uses_alone():
    """The constant itself, another value for a parameter of that name, and the number elsewhere are no repeats."""
    level = _default("alpha")
    source = (
        "def f(alpha: float = DEFAULT_MANN_KENDALL_ALPHA): ...\n"
        f"def add_basemap(alpha: float = {level + 1.0}): ...\n"
        f"def g(cell_size: float = {level}): ...\n"
    )
    assert not _written_out(source)


@pytest.mark.parametrize(
    "parameter, layers",
    [
        ("alpha", {"python": 7, "cli": 3}),
        ("period", {"python": 7, "cli": 3}),
        ("azimuth", {"python": 4, "cli": 2, "tool": 1}),
        ("altitude", {"python": 4, "cli": 2, "tool": 1}),
    ],
)
def test_a_changed_default_reaches_every_layer(census, parameter, layers):
    """Changing the constant changes the default of every function, flag and tool that offers it.

    Args:
        census: What every layer offers once the four defaults differ.
        parameter: The parameter whose default changed.
        layers: How many places offered the default when this guard landed.
    """
    old, new = _default(parameter), _changed(parameter)
    rows = [row for row in census if row[0] == parameter]
    behind = [where for _, _, where, default, _ in rows if default == old]
    assert not behind, (
        f"{parameter} changed to {new}, but these still offer {old}: {behind}"
    )
    for layer, expected in layers.items():
        found = [
            w for _, kind, w, default, _ in rows if (kind, default) == (layer, new)
        ]
        assert len(found) >= expected, (
            f"{parameter}: {len(found)} {layer} default(s) come from the constant, and {expected} did: {found}"
        )


def test_the_help_of_a_flag_shows_its_default(census):
    """The number in the help text is the one the flag has, also after the constant changed."""
    wrong = [
        f"{where} --{parameter}: {text!r}"
        for parameter, layer, where, default, text in census
        if layer == "cli" and f"(default: {default:g})" not in text
    ]
    assert not wrong, f"these help texts do not show the default of their flag: {wrong}"


@pytest.mark.parametrize(
    "parameter, verbs",
    [
        (
            "alpha",
            {
                "collection analytics mann-kendall",
                "nc calc mann-kendall",
                "mesh analysis mann-kendall",
            },
        ),
        ("period", {"collection analytics harmonic", "mesh analysis harmonic"}),
    ],
)
def test_a_flag_with_one_meaning_is_described_in_one_way(census, parameter, verbs):
    """The verbs on which a flag means the same give it the same help text.

    `--period` of `nc calc harmonic` is left out: it is in the units of the dimension, not in days.

    Args:
        census: What every layer offers once the four defaults differ.
        parameter: The parameter that the flag sets.
        verbs: The verbs on which it means the same.
    """
    texts = {
        where: text
        for name, layer, where, _, text in census
        if (name, layer) == (parameter, "cli") and where in verbs
    }
    assert set(texts) == verbs
    assert len(set(texts.values())) == 1, (
        f"--{parameter} is described differently: {texts}"
    )


def _states_default(text: str, value: float) -> bool:
    """Return whether `text` says that the default is `value`, such as "(default `0.05`)" or "Defaults to 315"."""
    said = rf"\bdefault(s to)? `?{re.escape(f'{value:g}')}(?!\.?\d)"
    return re.search(said, " ".join(text.split()), re.IGNORECASE) is not None


def test_the_docstrings_state_the_shared_defaults(census):
    """A docstring that documents one of the parameters says its default, because its signature names the constant."""
    silent = [
        f"{where} ({parameter} = {_default(parameter):g})"
        for parameter, layer, where, default, text in census
        if (layer, default) == ("python", _changed(parameter))
        and text
        and not _states_default(text, _default(parameter))
    ]
    assert not silent, (
        f"these docstrings do not state the default of the parameter: {silent}"
    )
