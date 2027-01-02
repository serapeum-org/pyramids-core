"""Tests that the Claude Code plugin is released together with pyramids-core."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = "claude-plugin/.claude-plugin/plugin.json"


def test_a_release_bumps_the_plugin_version():
    """The plugin carries the package version, and commitizen moves both together."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugin = json.loads((_ROOT / _MANIFEST).read_text(encoding="utf-8"))
    assert plugin["version"] == config["project"]["version"]
    assert f'{_MANIFEST}:"version"' in config["tool"]["commitizen"]["version_files"]


def test_a_release_updates_the_marketplace():
    """Only a bundle run that published to PyPI moves the marketplace, and no code is checked out."""
    text = (_ROOT / ".github/workflows/marketplace.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    # YAML reads the key `on` as `True`.
    assert workflow[True]["workflow_run"]["workflows"] == ["Bundle PyPI Wheels"]
    job = workflow["jobs"]["marketplace"]
    assert "github.event.workflow_run.conclusion == 'success'" in job["if"]
    assert "github.event.workflow_run.event == 'workflow_run'" in job["if"]
    assert "head_repository.full_name == github.repository" in job["if"]
    # The job holds a token for another repository, so it must not run code of a branch.
    assert not any("actions/checkout" in step.get("uses", "") for step in job["steps"])
    # A failed `gh` does not stop the step inside a test, so its result is assigned first.
    assert not any('[ "$(gh ' in step.get("run", "") for step in job["steps"])
