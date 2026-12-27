"""Conformance kit for `pyramids.cli_commands` plugins.

A plugin that raises while registering is skipped so that it cannot break the CLI, and its commands
are then missing. This kit registers the plugin on an empty parser and reports what went wrong. The
parser has none of pyramids' own commands, so a name that clashes with one of them is not reported
here; `pyramids plugins list` shows it as an error.

Usage in a plugin's tests:

```python
from pyramids.cli_plugin_conformance import assert_cli_plugin_conforms
from my_plugin.cli import add_citymodels_commands

def test_commands_register():
    assert_cli_plugin_conforms(add_citymodels_commands)
```
"""

from __future__ import annotations

import argparse
from typing import Any

from pyramids.base._driver_discovery import PLUGIN_CONTRACTS

__all__ = ["assert_cli_plugin_conforms", "check_cli_plugin"]


def check_cli_plugin(register: Any) -> list[str]:
    """Return why a CLI registration callable does not conform to the contract.

    Args:
        register: The `add_<domain>_commands(sub)` callable the entry point loads.

    Returns:
        A list with the one problem found; empty when the callable registers a command.

    Examples:
        - A callable that adds a command conforms:
            ```python
            >>> from pyramids.cli_plugin_conformance import check_cli_plugin
            >>> def add_demo_commands(sub):
            ...     parser = sub.add_parser("demo")
            >>> check_cli_plugin(add_demo_commands)
            []

            ```
        - One that adds nothing is reported:
            ```python
            >>> from pyramids.cli_plugin_conformance import check_cli_plugin
            >>> check_cli_plugin(lambda sub: None)
            ['registered no command']

            ```
    """
    problems: list[str] = []
    if not callable(register):
        problems.append(f"the entry point must load a callable, got {register!r}")
    else:
        sub = argparse.ArgumentParser(prog="pyramids").add_subparsers()
        try:
            register(sub)
        except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
            problems.append(f"raised while registering: {error!r}")
        else:
            if not sub.choices:
                problems.append("registered no command")
    return problems


def assert_cli_plugin_conforms(register: Any) -> None:
    """Raise when a CLI registration callable departs from the contract.

    Args:
        register: The `add_<domain>_commands(sub)` callable the entry point loads.

    Raises:
        AssertionError: The callable does not conform; the message says why.
    """
    problems = check_cli_plugin(register)
    if problems:
        group = PLUGIN_CONTRACTS["cli_commands"].group
        raise AssertionError(
            f"plugin does not conform to {group}:\n- " + "\n- ".join(problems)
        )
