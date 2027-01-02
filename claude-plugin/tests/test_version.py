"""Tests that the Claude Code plugin is released together with pyramids-core."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST = "claude-plugin/.claude-plugin/plugin.json"


def test_a_release_bumps_the_plugin_version():
    """The plugin carries the package version, and commitizen moves both together."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugin = json.loads((_ROOT / _MANIFEST).read_text(encoding="utf-8"))
    assert plugin["version"] == config["project"]["version"]
    assert f'{_MANIFEST}:"version"' in config["tool"]["commitizen"]["version_files"]
