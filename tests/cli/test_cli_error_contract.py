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
    for prefix, leaf in _leaf_verbs(_build_parser()):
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
