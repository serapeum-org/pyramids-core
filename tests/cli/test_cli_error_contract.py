"""The CLI's one-line-error contract, asserted over every leaf verb rather than three modules.

`src/pyramids/cli.py:220-240` is the single place the contract is implemented: a tuple of expected
user-error types prints `error: {exc}` and exits 1 (`:231`), and anything else falls to the bare
`except Exception` and prints `error: unexpected failure: {exc}` (`:239`). No verb module writes
stderr itself -- `grep -c stderr src/pyramids/cli_dataset_inspect.py` is 0 -- so the *prefix* cannot
regress from a verb, and a traceback cannot leak at all unless `PYRAMIDS_DEBUG` re-raises.

What a verb can regress is which branch it lands in. Raising a type outside the tuple at `:221-227`
degrades a perfectly ordinary user error into `error: unexpected failure: ...`, which reads to the
user as an internal bug. That was asserted in 3 of 46 CLI test modules; 35 modules and 942 tests
said nothing about it, including the whole mesh tier.

This drives every leaf verb that takes a single positional with a path that does not exist -- the
one user error every such verb shares -- and requires each to land in the handled branch. The two
acceptable outcomes are spelled out in `_classify`; `unexpected failure`, a traceback, and an
escaping exception are all failures.
"""

from __future__ import annotations

import contextlib
import io
from argparse import ArgumentParser

import pytest

from pyramids.cli import _build_parser, main

pytestmark = pytest.mark.core

_MISSING = "no_such_input_file_xyz.tif"

# Measured when this landed: 98 leaf verbs take a single positional, 64 of which reach their
# handler on a bare path (the rest need a mandatory option, so argparse rejects the argv first).
# The floor guards against a discovery change silently emptying the table.
_MINIMUM_REACHABLE_VERBS = 60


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


def _single_positional_verbs() -> list[tuple[str, list[str]]]:
    """Return `(label, argv)` for each leaf verb taking exactly one positional argument."""
    verbs = []
    for prefix, leaf in _leaf_verbs(_build_parser()):
        positionals = [
            action
            for action in leaf._actions
            if not action.option_strings and action.dest != "help"
        ]
        if len(positionals) == 1:
            verbs.append((" ".join(prefix), [*prefix, _MISSING]))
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


@pytest.mark.parametrize(
    "label, argv",
    _single_positional_verbs(),
    ids=lambda value: value if isinstance(value, str) else "",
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


def test_the_verb_table_is_not_empty():
    """The parametrized table must actually reach verbs, or the guard above passes vacuously.

    Test scenario:
        A refactor of the parser tree that breaks `_leaf_verbs` would silently collapse the table
        to nothing and leave the contract unasserted, which is the failure mode this whole module
        exists to fix. 98 leaf verbs took a single positional when this landed, 64 of which reach
        their handler on a bare path.
    """
    reachable = [
        label
        for label, argv in _single_positional_verbs()
        if _classify(argv)[0] == "handled"
    ]
    assert len(reachable) >= _MINIMUM_REACHABLE_VERBS, (
        f"only {len(reachable)} leaf verbs reached their handler on a missing path, below the "
        f"floor of {_MINIMUM_REACHABLE_VERBS} measured when this landed. The parser walk or the "
        f"positional filter has probably stopped matching: {sorted(reachable)}"
    )
