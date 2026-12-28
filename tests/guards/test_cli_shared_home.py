"""Guard: what every CLI module needs has one home, `src/pyramids/_cli_shared.py`.

A new CLI verb is written by copying the nearest module, and a copy keeps every test green. That is how one
sentence about `--overwrite` came to be declared in 25 modules and spelled differently in three more (#2075).
These checks read the CLI modules as syntax trees, so that a call or an assignment split over several lines is
still seen, and fail when a module declares something the shared home already holds.

Per-verb help is meant to differ, and nothing here asks a flag to read the same on every verb: `--output` says
what each verb writes. Only a sentence that the shared home holds may not be typed again.

Nothing is imported from the package, so this runs in the bare-wheel `-m core` job.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "pyramids"
_SHARED = "src/pyramids/_cli_shared.py"

_HELP_NAME = re.compile(r"_?HELP_")

# One sentence used to be spelled two ways. The spelling on the left lost.
_RETIRED_SPELLINGS = {
    "if it exists": "if it already exists",
    "zero-based": "0-based",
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
        if (
            named
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            found.append((node.value.value, node.lineno))
    return found


def _inline_help(tree: ast.Module) -> list[tuple[str, int]]:
    """Return `(sentence, line)` for each `help="..."` written at a call."""
    return [
        (keyword.value.value, keyword.value.lineno)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "help"
        and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, str)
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
