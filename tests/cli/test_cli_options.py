"""The options of every command, against the list in `cli_options.txt`."""

import argparse
from pathlib import Path

import pytest

from pyramids import cli

pytestmark = pytest.mark.core
LIST = Path(__file__).with_name("cli_options.txt")


def _options(parser, path=()):
    """One line per option: the command, the option, and whether it is required or its default."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                yield from _options(sub, (*path, name))
        elif action.option_strings and action.dest != "help":
            state = "required" if action.required else f"default {action.default!r}"
            yield f"{' '.join(path)} {action.option_strings[-1]}: {state}"


def test_options_are_the_listed_ones():
    """A changed default, or an option that stops being required, shows up as a changed line."""
    found = sorted(set(_options(cli._build_parser())))
    listed = LIST.read_text(encoding="utf-8").splitlines()
    assert found == listed, (
        f"new or changed: {sorted(set(found) - set(listed))}; gone: {sorted(set(listed) - set(found))}. "
        f"If that is intended, update {LIST.name}."
    )
