"""Guard how this repo pins the shared composite actions from `serapeum-org/github-actions`.

The org convention is pin-by-SHA with the tag in a trailing comment, and that comment is the only
human-readable record of which version is running. Until #1784 three of the four actions pinned
`e65132ca` -- a commit tagged **only** `github-release/v1.6.0` -- under comments naming
`pypi-release/v1.6.0`, `mkdocs/v1.6.0` and `pixi/v1.6.0`, none of which was ever released. The pins
worked; the comments pointed at nothing, so neither "which version is this?" nor "is it current?"
could be answered without resolving SHAs by hand.

These are assertions over the workflows rather than a test suite: the change they protect is CI
configuration with no importable unit, and resolving a tag to a SHA needs the infra repo over the
network, which a unit test must not do. So each assertion encodes a consequence that *is* readable
offline -- the one namespace `e65132ca` is legitimately tagged in, an input the newer action no
longer accepts, and an input it newly offers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# Pure text inspection of committed workflows -- no osgeo, no built wheel -- so this belongs in the
# `core` selection alongside the other CI-wiring guards.
pytestmark = pytest.mark.core

_WORKFLOWS = sorted(
    (Path(__file__).resolve().parents[2] / ".github" / "workflows").glob("*.yml")
)

# The only tag `e65132ca` carries is `github-release/v1.6.0`, so `release/github` is the one action
# that may pin it. Verify with `git tag --points-at e65132ca` in serapeum-org/github-actions.
_GITHUB_RELEASE_ONLY_COMMIT = "e65132ca10fc27245cfd787c2148ddac3b44e668"

_PIN = re.compile(
    r"uses:\s*serapeum-org/github-actions/actions/(?P<action>[\w/-]+)@(?P<sha>[0-9a-f]{40})"
)


def _pins() -> list[tuple[Path, int, str, str]]:
    """Return every shared-action pin as `(workflow, line number, action path, SHA)`."""
    found = []
    for workflow in _WORKFLOWS:
        lines = workflow.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            match = _PIN.search(line)
            if match:
                found.append((workflow, number, match["action"], match["sha"]))
    return found


def _call_site_inputs(workflow: Path, line_number: int) -> str:
    """Return the `with:` block that follows a `uses:` line, as raw text.

    The block runs to the end of the step: `with:` is a *sibling* of `uses:` at the same
    indentation, not a child of it, so it ends at the first line indented less than the `uses:`
    line, or at the next `- ` item at that same indentation. Reading the text rather than parsing
    the YAML keeps the trailing tag comments this module is about, which a parser would drop.

    Args:
        workflow: The workflow file to read.
        line_number: 1-indexed line of the `uses:` key whose inputs are wanted.

    Returns:
        The following block's text, newline-joined; empty when the step passes no inputs.
    """
    lines = workflow.read_text(encoding="utf-8").splitlines()
    uses = lines[line_number - 1]
    indent = len(uses) - len(uses.lstrip())
    block = []
    for line in lines[line_number:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            block.append(line)
            continue
        own_indent = len(line) - len(line.lstrip())
        if own_indent < indent or (own_indent == indent and stripped.startswith("- ")):
            break
        block.append(line)
    return "\n".join(block)


class TestSharedActionPinsNameATagThatExists:
    """#1784's criteria, each as a consequence readable without resolving tags over the network."""

    def test_only_release_github_pins_the_github_release_only_commit(self):
        """`e65132ca` is tagged in one namespace, so exactly one action may pin it."""
        trespassers = [
            f"{workflow.name}:{number} {action}"
            for workflow, number, action, sha in _pins()
            if sha == _GITHUB_RELEASE_ONLY_COMMIT and action != "release/github"
        ]

        assert not trespassers, (
            f"these call sites pin {_GITHUB_RELEASE_ONLY_COMMIT[:7]}, which carries no tag in their "
            f"own action's namespace: {trespassers}. Their version comments would name a tag that "
            f"was never released (#1784) -- pin the newest tag in each action's own namespace"
        )

    def test_no_mkdocs_deploy_call_site_passes_the_removed_deploy_token_input(self):
        """`mkdocs/v2.0.0` deleted `deploy-token`; passing it logs an "Unexpected input(s)" warning.

        Test scenario:
            The input was declared `required: true` but no command ever read it -- the gh-pages push
            authenticates with the credential `actions/checkout` persists, which is why removing it
            is safe as long as each deploy job keeps `contents: write` and checkout's default
            `persist-credentials: true`.
        """
        offenders = [
            f"{workflow.name}:{number}"
            for workflow, number, action, _ in _pins()
            if action == "mkdocs-deploy"
            and "deploy-token:" in _call_site_inputs(workflow, number)
        ]

        assert not offenders, (
            f"these mkdocs-deploy call sites still pass `deploy-token`: {offenders}. mkdocs/v2.0.0 "
            f"removed that input, so every run logs an 'Unexpected input(s)' warning (#1784)"
        )

    def test_every_shared_action_call_site_pins_the_package_manager_version(self):
        """Nothing may let pixi float to `latest` once the action exposes a pin for it.

        Test scenario:
            Every setup-pixi step in this repo pins `v0.84.2`. Before #1784 the publish step had no
            way to and said so in a six-line comment tracking the upstream request; the input
            shipped in `pypi-release/v1.1.0`, so the pin is now expressible everywhere.
        """
        sites = [
            (workflow, number, action)
            for workflow, number, action, _ in _pins()
            if action in {"release/pypi", "mkdocs-deploy"}
        ]

        assert sites, (
            "no release/pypi or mkdocs-deploy call site found -- this guard must follow it"
        )
        for workflow, number, action in sites:
            inputs = _call_site_inputs(workflow, number)
            assert "package-manager-version:" in inputs, (
                f"{workflow.name}:{number} ({action}) does not pass `package-manager-version`, so "
                f"the pixi it installs floats to latest while every other step pins it (#1784)"
            )

    def test_each_action_is_pinned_to_one_sha_across_the_repo(self):
        """Two call sites of one action on different SHAs means a bump was applied by halves."""
        by_action: dict[str, set[str]] = {}
        for _, _, action, sha in _pins():
            by_action.setdefault(action, set()).add(sha)
        split = {
            action: sorted(shas) for action, shas in by_action.items() if len(shas) > 1
        }

        assert not split, (
            f"these actions are pinned to more than one SHA: {split}. A partially-applied bump "
            f"leaves two versions of one action running in the same repo"
        )
