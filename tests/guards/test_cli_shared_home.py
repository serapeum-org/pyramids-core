"""Guard: what every CLI module needs has one home, `src/pyramids/_cli_shared.py`.

A new CLI verb is written by copying the nearest module, and a copy keeps every test green. That is how one
sentence about `--overwrite` came to be declared in 25 modules and spelled differently in three more (#2075),
how `KEY=VALUE` came to be split in twelve places to three standards (#2081), and how 65 calls came to print
JSON without going through `emit` (#2082).

These checks read the CLI modules as syntax trees, so that a call or an assignment split over several lines is
still seen, and fail when a module declares something the shared home already holds.

Per-verb help is meant to differ, and nothing here asks a flag to read the same on every verb: `--output` says
what each verb writes. Only a sentence that the shared home holds may not be typed again.

Nothing is imported from the package, so this runs in the bare-wheel `-m core` job.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "pyramids"
_SHARED = "src/pyramids/_cli_shared.py"

_STRING_SPLITTERS = {"partition", "rpartition", "split", "rsplit", "count"}

_HELP_NAME = re.compile(r"_?HELP_")

# One sentence used to be spelled several ways. The spellings on the left lost.
_RETIRED_SPELLINGS = {
    "if it exists": "if it already exists",
    "zero-based": "0-based",
    "for a multi-layer source": "for multi-layer sources",
    "in a multi-layer source": "for multi-layer sources",
    "inferred from the extension": "inferred from extension",
    "inferred from the output extension": "inferred from extension",
}


def _cli_sources() -> dict[str, str]:
    """Map the repo-relative path of every CLI module, the shared home included, to its text."""
    modules = [
        *_SRC.glob("cli*.py"),
        *_SRC.glob("_cli*.py"),
        _SRC / "processing" / "cli.py",
    ]
    return {
        path.relative_to(_REPO).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(modules)
    }


def _normalise(text: str) -> str:
    """Return `text` as compared here: retired spellings, case, spacing and a final stop do not count."""
    result = " ".join(text.split()).casefold().rstrip(".")
    for retired, kept in _RETIRED_SPELLINGS.items():
        result = result.replace(retired, kept)
    return result


def _literal_text(node: ast.AST | None) -> str | None:
    """Return the text of a string or an f-string, with `{...}` for each value an f-string fills in."""
    text = None
    if isinstance(node, ast.JoinedStr):
        text = "".join(_literal_text(part) or "{...}" for part in node.values)
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value
    return text


def _help_constants(tree: ast.Module) -> list[tuple[str, int]]:
    """Return `(sentence, line)` for each module-level `HELP_*` or `_HELP_*` string."""
    found = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            targets = []
        named = any(
            isinstance(target, ast.Name) and _HELP_NAME.match(target.id)
            for target in targets
        )
        sentence = _literal_text(node.value) if named else None
        if sentence is not None:
            found.append((sentence, node.lineno))
    return found


def _inline_help(tree: ast.Module) -> list[tuple[str, int]]:
    """Return `(sentence, line)` for each `help="..."` written at a call."""
    return [
        (sentence, keyword.value.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "help"
        and (sentence := _literal_text(keyword.value)) is not None
    ]


def _splits_a_pair(call: ast.Call) -> bool:
    """Return whether `call` splits a string at `=` or counts the `=` in it."""
    arguments = [*call.args, *(keyword.value for keyword in call.keywords)]
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr in _STRING_SPLITTERS
        and any(
            isinstance(argument, ast.Constant) and argument.value == "="
            for argument in arguments
        )
    )


def _prints_json(call: ast.Call) -> bool:
    """Return whether `call` is a `print` with a `json.dumps` anywhere in its arguments."""
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == "print"
        and any(
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in {"json.dumps", "dumps"}
            for argument in call.args
            for node in ast.walk(argument)
        )
    )


def _calls_outside_the_home(
    sources: dict[str, str], matches: Callable[[ast.Call], bool]
) -> list[str]:
    """Return `file:line` for each call that `matches` in a module other than the shared home."""
    return [
        f"{path}:{node.lineno}"
        for path, text in sources.items()
        if path != _SHARED
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call) and matches(node)
    ]


def _repeated_constants(sources: dict[str, str]) -> dict[str, list[str]]:
    """Map each help sentence that more than one module declares to the places that declare it."""
    places: dict[str, list[tuple[str, int]]] = {}
    for path, text in sources.items():
        for sentence, line in _help_constants(ast.parse(text)):
            places.setdefault(_normalise(sentence), []).append((path, line))
    return {
        sentence: [f"{path}:{line}" for path, line in found]
        for sentence, found in places.items()
        if len({path for path, _ in found}) > 1
    }


def _retyped_shared_prose(sources: dict[str, str]) -> list[str]:
    """Return `file:line sentence` for each help text that repeats a sentence of the shared home."""
    owned = {
        _normalise(sentence)
        for sentence, _ in _help_constants(ast.parse(sources[_SHARED]))
    }
    return [
        f"{path}:{line} {sentence!r}"
        for path, text in sources.items()
        if path != _SHARED
        for sentence, line in (
            *_help_constants(ast.parse(text)),
            *_inline_help(ast.parse(text)),
        )
        if _normalise(sentence) in owned
    ]


def _retired_spellings(sources: dict[str, str]) -> list[str]:
    """Return `file:line 'old' -> 'new' in sentence` for each help text with a retired spelling."""
    return [
        f"{path}:{line} {retired!r} -> {kept!r} in {sentence!r}"
        for path, text in sources.items()
        for sentence, line in (
            *_help_constants(ast.parse(text)),
            *_inline_help(ast.parse(text)),
        )
        for retired, kept in _RETIRED_SPELLINGS.items()
        if retired in sentence.casefold()
    ]


class TestHelpProse:
    """Each shared help sentence is written once, in one spelling."""

    def test_no_help_sentence_is_declared_in_two_modules(self):
        """A help constant that a second module needs belongs in the shared home."""
        repeated = _repeated_constants(_cli_sources())
        assert not repeated, (
            f"these help sentences are declared in more than one CLI module. Keep one as a "
            f"`HELP_*` constant in {_SHARED} and import it: {repeated}"
        )

    def test_shared_help_prose_is_imported_and_not_typed_again(self):
        """A sentence the shared home holds may not be written out in a CLI module."""
        retyped = _retyped_shared_prose(_cli_sources())
        assert not retyped, (
            f"these help texts repeat a sentence that {_SHARED} already holds. Import its "
            f"`HELP_*` constant instead: {retyped}"
        )

    def test_a_retired_spelling_does_not_come_back(self):
        """Where two spellings of one sentence existed, only the kept one may be used."""
        retired = _retired_spellings(_cli_sources())
        assert not retired, f"these help texts use a retired spelling: {retired}"

    def test_the_shared_home_holds_help_prose(self):
        """The scan must see the shared vocabulary, or the checks above pass on nothing."""
        owned = _help_constants(ast.parse(_cli_sources()[_SHARED]))
        assert len(owned) >= 20, (
            f"only {len(owned)} `HELP_*` constants found in {_SHARED}; either the shared help "
            f"prose moved, or this scan no longer recognises it"
        )

    @pytest.mark.parametrize(
        "module",
        [
            '_HELP_OUT = "destination raster path"\n',
            '_HELP_OUT: str = "destination raster path"\n',
            '_HELP_OUT = (\n    "destination "\n    "raster path"\n)\n',
            '_HELP_OUT = "Destination raster path."\n',
            'parser.add_argument(\n    "output",\n    help="destination raster path",\n)\n',
        ],
        ids=["constant", "annotated", "split", "case-and-stop", "inline"],
    )
    def test_a_retyped_sentence_is_found_however_it_is_written(self, module):
        """The scan reports a repeated sentence in each form a module can write it.

        Args:
            module: Source of a CLI module that repeats a shared sentence.
        """
        sources = {
            _SHARED: 'HELP_DST_RASTER = "destination raster path"\n',
            "src/pyramids/cli_new.py": module,
        }
        assert len(_retyped_shared_prose(sources)) == 1

    def test_a_retyped_sentence_that_shows_a_default_is_found(self):
        """A sentence that fills in its default from a constant is compared like any other."""
        sources = {
            _SHARED: 'HELP_LEVEL = f"significance level (default: {LEVEL:g})"\n',
            "src/pyramids/cli_new.py": (
                'parser.add_argument("--alpha", help=f"significance level (default: {ALPHA})")\n'
            ),
        }
        assert len(_retyped_shared_prose(sources)) == 1

    @pytest.mark.parametrize(
        "first, second",
        [
            (
                "replace the output if it exists",
                "replace the output if it already exists",
            ),
            ("zero-based band index", "0-based band index"),
        ],
        ids=["overwrite", "band"],
    )
    def test_two_spellings_count_as_one_sentence(self, first, second):
        """The pairs that differed in spelling only are reported as one repeated sentence.

        Args:
            first: The retired spelling.
            second: The kept spelling.
        """
        sources = {
            "src/pyramids/cli_a.py": f'_HELP_X = "{first}"\n',
            "src/pyramids/cli_b.py": f'_HELP_X = "{second}"\n',
        }
        assert list(_repeated_constants(sources)) == [second]
        assert len(_retired_spellings(sources)) == 1

    def test_help_that_says_what_one_verb_does_is_left_alone(self):
        """Different sentences for one flag are not reported."""
        sources = {
            _SHARED: 'HELP_DST_VECTOR = "destination vector path"\n',
            "src/pyramids/cli_a.py": '_HELP_OUT = "write the outline polygon here"\n',
            "src/pyramids/cli_b.py": '_HELP_OUT = "write the bin edges here"\n',
        }
        assert not _repeated_constants(sources)
        assert not _retyped_shared_prose(sources)


class TestPairTokens:
    """`KEY=VALUE` is split by `split_pair`, so a malformed token gives one error everywhere."""

    def test_no_module_splits_a_pair_itself(self):
        """A module that needs the two halves calls `split_pair`."""
        found = _calls_outside_the_home(_cli_sources(), _splits_a_pair)
        assert not found, (
            f"these calls split a `KEY=VALUE` token by hand. Use `split_pair` from {_SHARED}, "
            f"which rejects a malformed token and names the flag it was given to: {found}"
        )

    @pytest.mark.parametrize(
        "statement",
        [
            'key, _, value = token.partition("=")',
            'old, new = token.split("=")',
            'key, value = token.split("=", 1)',
            'key, value = token.split(sep="=")',
            'bad = token.count("=") != 1',
            'key, _, value = token.rpartition(\n    "="\n)',
        ],
    )
    def test_each_way_of_splitting_is_found(self, statement):
        """The scan sees every string method that takes a pair apart.

        Args:
            statement: One statement of a CLI module.
        """
        assert _calls_outside_the_home({"cli_new.py": statement}, _splits_a_pair)

    def test_splitting_at_something_else_is_left_alone(self):
        """A comma-separated list is not a pair."""
        source = {"cli_new.py": 'items = raw.split(",")\n'}
        assert not _calls_outside_the_home(source, _splits_a_pair)


class TestJsonSink:
    """JSON is printed by `emit`, which turns NaN into `null` and NumPy scalars into numbers."""

    def test_no_module_prints_json_itself(self):
        """A module that has a payload passes it to `emit`."""
        found = _calls_outside_the_home(_cli_sources(), _prints_json)
        assert not found, (
            f"these calls print JSON without `emit` from {_SHARED}. A bare `json.dumps` writes "
            f"NaN, which is not JSON, and fails on a NumPy scalar: {found}"
        )

    @pytest.mark.parametrize(
        "statement",
        [
            "print(json.dumps(payload))",
            "print(\n    json.dumps(\n        payload\n    )\n)",
            "print(json.dumps(json_sanitize(payload)))",
            "print(dumps(payload))",
            'print(f"{json.dumps(payload)}")',
        ],
        ids=["one-line", "split", "sanitised", "imported-name", "f-string"],
    )
    def test_each_way_of_printing_json_is_found(self, statement):
        """The scan reports the call however it is laid out.

        Args:
            statement: One statement of a CLI module.
        """
        assert _calls_outside_the_home({"cli_new.py": statement}, _prints_json)

    def test_writing_json_to_a_file_is_left_alone(self):
        """Only printing is the sink's job."""
        source = {"cli_new.py": "handle.write(json.dumps(payload))\n"}
        assert not _calls_outside_the_home(source, _prints_json)
