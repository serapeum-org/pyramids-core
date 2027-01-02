# pyramids agent plugin

Describe what you need from a raster, vector or NetCDF file in plain words. The skills in this folder tell an AI agent
which `pyramids` commands to run, what to check in the result, and when to ask you first.

This page is for developers of the plugin. Users read the
[documentation page](https://github.com/serapeum-org/pyramids-core/blob/main/docs/claude-code-plugin.md).

## Install

```
/plugin marketplace add serapeum-org/marketplace
/plugin install pyramids@serapeum
```

This works from the first pyramids-core release after 0.92.0.

## Not a companion package

"Plugin" has two meanings in this repository:

- **A companion package,** such as `pyramids-eo` or `pyramids-lazy`. It is a Python package that adds features to
  pyramids. [`docs/plugins.md`](../docs/plugins.md) lists them, and `pyramids plugins list` shows the installed ones.
- **This folder,** a plugin for an AI agent. It holds text files and no library code, and it is not part of the wheel or
  the sdist.

So this one is always called the "agent plugin", its folder is `agent-plugin/`, and its workflows are named
`Agent Plugin - ...`.

## What is only for Claude Code

The skills are plain `SKILL.md` files with a name, a description and `pyramids` commands. They name no agent, so any
tool that reads such files can use them. **They were only tried with Claude Code so far.** The rest is made for it:

| Part | For |
|---|---|
| `skills/`, and the tests of their commands | Any agent |
| `.claude-plugin/plugin.json` | Claude Code, which wants this name for the folder |
| `evals/` and `agent-plugin-evals.yml` | Claude Code, because they run `claude plugin eval` |
| `marketplace.yml` | Claude Code, because it updates a marketplace of Claude Code plugins |

A manifest for another tool can be added next to `.claude-plugin/`.

## Requirements

- Claude Code, or another agent that reads `SKILL.md` files
- Python 3.11 or newer, with a pyramids-core at least as new as the plugin

## Try it from a local checkout

```bash
pixi run -e dev claude --plugin-dir ./agent-plugin
```

`pixi run` gives Claude the pyramids of the same checkout, which the skills describe. It can be ahead of the last
release. The plugin is loaded for that session only.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/pyramids:inspect-data` | Says what is in a file, and whether it looks right |
| `/pyramids:convert-data` | Changes the format, makes a COG, and takes a variable out of a NetCDF file |
| `/pyramids:crop-and-reproject` | Cuts to an area, changes the CRS or the cell size, matches another grid, and merges |
| `/pyramids:extract-values` | Gives statistics for each polygon, and values at points |
| `/pyramids:summarise-time` | Makes weekly, monthly or yearly values from a stack of rasters |
| `/pyramids:install-pyramids` | Finds, installs or upgrades pyramids, its extras and `pyramids-lazy` |

Each skill has one job. The other five send the agent to `install-pyramids` when the `pyramids` command is missing.

### Rules for a skill

- **The description decides whether the skill starts.** Name what users say, such as file types and tasks, and say
  what the skill is not for. Claude Code cuts a description after 1,536 characters, and all skills of a user share a
  limited space, so the six together stay below 3,000.
- **Short.** Put longer tables in `references/`, and link them.
- **Take options from `--help`, not from a list in the skill.** A list gets old. Name only the traps, and try each one
  on a real file first.
- **No real names in a command that the user has to choose from,** such as a CRS or a method. Write `CRS` or `METHOD`,
  or the agent takes the example and does not offer a choice.
- **Say exactly when to ask:** before a file is replaced, when a file has no CRS, and when the resampling method
  changes the result.
- **Always check the result,** and say it plainly when it is empty or has only a few cells.
- **The same rule in two skills is the same sentence.** A test compares them.
- **No agent by name, and none of its variables.** A skill has to work in every tool that can read it.

## Layout

```
agent-plugin/
  .claude-plugin/plugin.json      name, version (set by the release) and description
  README.md                       this page
  skills/<name>/SKILL.md          one folder per skill, with its instructions
  skills/<name>/references/       longer guides, which the agent opens only when it needs them
  evals/<name>/                   one request to Claude with its checks, run by hand
  evals/files/                    the sample files of the requests
  tests/                          tests for the version, and for the names that the pages use
```

## Check a change

```bash
claude plugin validate agent-plugin --strict
pixi run -e bare pytest agent-plugin/tests
```

The first command checks the format and costs nothing. The tests are outside `tests/`, so the main test suite does not
collect them. They run in their own workflow, `Agent Plugin - Tests` (`.github/workflows/agent-plugin.yml`), on
Ubuntu and on Windows, for every pull request that changes the plugin or the command line.

The tests check the text of the pages. What Claude does with them is checked by the requests in
[`evals/`](evals/README.md), which cost money and are started by hand.

## Release

The plugin is released together with pyramids-core and has the same version number:

1. `github-release` bumps the version with commitizen, which also writes it into `.claude-plugin/plugin.json`, because
   `[tool.commitizen]` in `pyproject.toml` names that file in `version_files`. Then it makes the tag.
2. `Bundle PyPI Wheels` builds that commit and publishes it to PyPI.
3. `Marketplace - Update` (`.github/workflows/marketplace.yml`) opens a pull request in
   [serapeum-org/marketplace](https://github.com/serapeum-org/marketplace) that moves the `ref` of pyramids to the new
   tag.
4. Somebody merges it. From then on, a new install and `claude plugin update pyramids@serapeum` give the new version.

The pull request cannot be approved by the account of the token, because GitHub counts that account as its author.
Somebody else approves it, or the owner merges it.

`Marketplace - Update` is a workflow of its own and not a job of the bundle, because `PyPI Install Test` and the
benchmarks skip a bundle run that failed. So an expired token cannot switch them off. To offer a version again, start
the workflow by hand: `gh workflow run marketplace.yml -f version=VERSION`.

### The first entry in the marketplace

The workflow only changes an entry that exists. Add this one by hand to `plugins` in `.claude-plugin/marketplace.json`
of the marketplace, after the first release that has the folder `agent-plugin/`, with that release as `VERSION`:

```json
{
  "name": "pyramids",
  "description": "Inspect, convert, crop, reproject and summarise raster, vector and NetCDF files in plain words",
  "source": {
    "source": "git-subdir",
    "url": "https://github.com/serapeum-org/pyramids-core.git",
    "path": "agent-plugin",
    "ref": "VERSION"
  }
}
```

- **`git-subdir` fetches only the folder.** This repository has about 2.5 GB on GitHub, and a marketplace that points
  to the whole of it would clone all of that.
- **`ref` is a tag and never `main`,** or users get instructions for commands that their pyramids does not have.
- Before you merge it, install from your branch of the marketplace, with an empty folder for the settings, so that
  your own Claude Code does not change:

```bash
export CLAUDE_CONFIG_DIR="$(mktemp -d)"
claude plugin marketplace add "https://github.com/serapeum-org/marketplace.git#my-branch"
claude plugin install pyramids@serapeum
claude plugin list
```

## Secrets

Two workflows need a token that GitHub does not provide by itself. Both are secrets of the organization `serapeum-org`,
and this repository can already use them:

| Secret | Used by | Kind of token | Lasts |
|---|---|---|---|
| `MARKETPLACE_TOKEN` | `marketplace.yml` | GitHub, can write to `serapeum-org/marketplace` | As long as you choose |
| `CLAUDE_CODE_OAUTH_TOKEN` | `agent-plugin-evals.yml` | Claude, from `claude setup-token` | One year |

- Without `MARKETPLACE_TOKEN`, the workflow only warns, and the `ref` in the marketplace has to be changed by hand.
  With an expired token it fails: renew the token and start the workflow by hand.
- Without `CLAUDE_CODE_OAUTH_TOKEN`, the test requests fail. They run Claude in the name of the account of that token,
  and count against its limits.
- Everybody who can push to this repository can use both secrets in a workflow.
- Never put a token in a file, an issue or a chat.

The [README of the earthlens plugin](https://github.com/serapeum-org/earthlens/blob/main/plugin/README.md#secrets)
has the scopes of both tokens, and the commands to create and renew them.

## License

GPL-3.0-only, the same as pyramids-core.
