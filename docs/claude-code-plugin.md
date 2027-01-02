# Claude Code plugin

The pyramids plugin for [Claude Code](https://code.claude.com/docs) lets you describe what you need from a raster,
vector or NetCDF file in plain words. Claude picks the `pyramids` commands, runs them in your own environment, checks
the result, and tells you what it found.

!!! note "Needs a release after 0.92.0"
    The plugin is not part of pyramids-core 0.92.0 or older, so the commands below only work with a later release.

!!! tip "Not a companion package"
    This page is about a plugin for Claude Code. The packages that add features to pyramids itself, such as
    `pyramids-eo` and `pyramids-lazy`, are on the [Plugins](plugins.md) page.

## What you need

- Claude Code
- Python 3.11 or newer. If pyramids is missing, or older than the plugin, Claude offers to install or upgrade it in the
  environment of your project

## Install

Run these two commands in Claude Code:

```
/plugin marketplace add serapeum-org/marketplace
/plugin install pyramids@serapeum
```

Then run `/reload-plugins`, or start a new session.

## Try it without installing

Get the repository at the version of pyramids-core that you have installed. `pyramids --version` prints it. Then start
Claude Code in your own project folder:

```bash
git clone --depth 1 --branch VERSION https://github.com/serapeum-org/pyramids-core.git
claude --plugin-dir path/to/pyramids-core/agent-plugin
```

Replace `VERSION` with that number, so that the plugin matches your pyramids. The plugin is loaded for that session
only, and nothing is installed.

## Your first request

Put a raster and a file with polygons in a folder, start Claude Code there, and ask:

> What is in dem.tif, and does it look right?

Claude tells you the CRS, the size of the grid, the cell size, the no-data value and the range of the values, and what
does not look right. Then let it change something:

> Clip dem.tif to basin.geojson and reproject it to UTM.

Claude compares the two files first, cuts the raster, reprojects it, and checks the result. It tells you where the new
file is, how many cells have data, and which UTM zone it took.

## Other things you can ask

> Convert rain.tif to a Cloud Optimized GeoTIFF.

> What is the mean elevation in each polygon of districts.gpkg?

> Make monthly totals from the daily rasters in rain/.

> Install pyramids in this project.

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/pyramids:inspect-data` | Says what is in a file, and whether it looks right |
| `/pyramids:convert-data` | Changes the format, makes a COG, and takes a variable out of a NetCDF file |
| `/pyramids:crop-and-reproject` | Cuts to an area, changes the CRS or the cell size, matches another grid, and merges |
| `/pyramids:extract-values` | Gives statistics for each polygon, and values at points |
| `/pyramids:summarise-time` | Makes weekly, monthly or yearly values from a stack of rasters |
| `/pyramids:install-pyramids` | Finds, installs or upgrades pyramids, its extras and `pyramids-lazy` |

The plugin works on files that you have. It does not download data.

## When Claude asks first

- **Something has to be installed,** such as pyramids itself, or `pyramids-lazy` for monthly and yearly values.
- **A file would be replaced.** Claude adds `--overwrite` only after you agreed.
- **A file has no CRS.** Claude asks which one it has, and does not guess.
- **The resampling method changes the result.** The nearest neighbour is right for classes such as land cover, and
  often wrong for measured values such as elevation. Claude asks, or tells you which method it took and why.
- **The format loses something,** such as the CRS in an ASCII grid.

## Check the result

A command can end without an error and still give a useless file. Read what Claude reports about the result before you
use it. These surprise people most often:

- **"Clip" means two things.** `pyramids raster clip` limits the values to a range. Cutting a raster to an area is
  `pyramids raster crop`. The plugin knows the difference, and you should know which one was used.
- **A crop keeps a cell when its centre is inside the polygon.** A small polygon can leave one cell, or none.
- **A box for a crop is in the CRS of the file,** not in longitude and latitude.
- **A month with missing days is summarised from the days that are there.** Claude tells you which periods are not
  complete.
- **Cells without data need care in a summary over time.** The commands leave out the no-data number that a file names.
  If your files use a number such as -9999 without naming it, Claude first writes copies that name it. Your own files
  stay as they are.

## Other agents

The steps on this page are for Claude Code. The skills themselves are plain text files that name no agent. They are in
[`agent-plugin/skills`](https://github.com/serapeum-org/pyramids-core/tree/main/agent-plugin/skills), one folder for
each, and a tool that reads `SKILL.md` files can use them. They were only tried with Claude Code so far.

## Update

Run these two commands in a terminal, then `/reload-plugins` in Claude Code:

```bash
claude plugin marketplace update serapeum
claude plugin update pyramids@serapeum
```

**Updates do not come by themselves.** Claude Code can install them for you, but that is off by default for this
marketplace. To turn it on, run `/plugin`, go to the **Marketplaces** tab, select `serapeum` and turn auto-update on.

A plugin that was loaded with `--plugin-dir` is read from your copy of the repository. After you upgrade pyramids, get
a new copy at the new version.

Keep pyramids up to date as well. The plugin has the same version number as the pyramids-core release that it was
written for.

## For maintainers

The [README of the plugin](https://github.com/serapeum-org/pyramids-core/blob/main/agent-plugin/README.md) describes
its layout, its tests, the release, and the two tokens that the workflows need, `MARKETPLACE_TOKEN` and
`CLAUDE_CODE_OAUTH_TOKEN`.

## Problems

For an error of a `pyramids` command, see [Troubleshooting](troubleshooting.md). For a wrong answer from the plugin
itself, [open an issue](https://github.com/serapeum-org/pyramids-core/issues) with your request and Claude's reply.
