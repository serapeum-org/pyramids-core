# pyramids plugin for Claude Code

Describe what you need from a raster, vector or NetCDF file in plain words. The plugin tells
[Claude Code](https://code.claude.com/docs) which `pyramids` commands to run, what to check in the result, and when to
ask you first.

This page is for developers of the plugin. Users read the
[documentation page](https://serapeum-org.github.io/pyramids-core/latest/claude-code-plugin/).

## Not a companion package

"Plugin" has two meanings in this repository:

- **A companion package,** such as `pyramids-eo` or `pyramids-lazy`. It is a Python package that adds features to
  pyramids. [`docs/plugins.md`](../docs/plugins.md) lists them, and `pyramids plugins list` shows the installed ones.
- **This folder,** a plugin for Claude Code. It holds text files and no library code, and it is not part of the wheel
  or the sdist.

So this one is always called the "Claude Code plugin", its folder is `claude-plugin/`, and its workflows are named
`Claude Plugin - ...`.

## Requirements

- Claude Code
- Python 3.11 or newer, with a pyramids-core at least as new as the plugin

## Try it from a local checkout

```bash
pixi run -e dev claude --plugin-dir ./claude-plugin
```

`pixi run` gives Claude the pyramids of the same checkout, which the skills describe. It can be ahead of the last
release. The plugin is loaded for that session only.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/pyramids:inspect-data` | Says what is in a file, and whether it looks right |

## Layout

```
claude-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  README.md                       this page
  skills/<name>/SKILL.md          one folder per skill, with its instructions
  skills/<name>/references/       longer guides, which Claude opens only when it needs them
  evals/                          requests to Claude with checks, run by hand
  tests/                          tests for the version, and for the names that the skills use
```

## Check a change

```bash
claude plugin validate claude-plugin --strict
pixi run -e bare pytest claude-plugin/tests
```

The first command checks the format and costs nothing. The tests are outside `tests/`, so the main test suite does not
collect them.

## Release

The plugin is released together with pyramids-core and has the same version number. Commitizen writes the new version
into `.claude-plugin/plugin.json` with every bump, because `[tool.commitizen]` in `pyproject.toml` names that file in
`version_files`. Claude Code offers an update to the users when that version changes.

## License

GPL-3.0-only, the same as pyramids-core.
