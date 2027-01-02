---
name: install-pyramids
description: Check, install or upgrade pyramids, the GIS package that is called `pyramids-core` on PyPI, and what it
  needs for plots, STAC, GeoParquet or computing in chunks (`viz`, `stac`, `parquet`, `pyramids-lazy`). Use when the
  user wants to install or update pyramids, when the `pyramids` command or module is not found, or when a command stops
  because an extra or `pyramids-lazy` is missing.
---

# Install or upgrade pyramids

- **Ask before you install, upgrade, remove or create anything**, and name the command. Go on without asking only if
  the user already said that you may install what you need.
- **The package is `pyramids-core`.** On PyPI, the name `pyramids` belongs to another project. On conda-forge, the
  package is `pyramids`. The module and the command are called `pyramids` in both.
- Never install into the system Python. Never use `sudo`, `--user` or `--break-system-packages`.
- Do not do the work in another way because pyramids is missing.

## 1. Find the environment

Take the first one that the project has, and use the same one for every later command:

1. **A uv project:** it has `uv.lock`.
   - With a `.venv`: `uv run --no-sync pyramids ...`.
   - With its environment in another folder, which `VIRTUAL_ENV` names: `uv run --active --no-sync pyramids ...`. Add
     `--active` to `uv add` as well.
   - With neither, pyramids is not installed. Do not look with `uv run`, because that creates a `.venv`, and without
     `--no-sync` it installs the whole project.
2. **A pixi project:** it has `pixi.toml`, or `[tool.pixi]` in `pyproject.toml`. Use `pixi run --as-is pyramids ...`,
   which installs nothing.
3. **`.venv` or `venv`** in the project folder. Call its programs by their path: `.venv/bin/pyramids`, or
   `.venv\Scripts\pyramids.exe` on Windows.
4. **The active environment,** if `VIRTUAL_ENV` or `CONDA_PREFIX` is set. Do not use conda's `base`.

## 2. Check what is there

```bash
pyramids --version
pyramids plugins list
```

The second command lists the companion packages that are installed, such as `lazy`.

- **`No module named pyramids`, or the command is not found:** it is not installed in this environment. Install it.
- **No `pyramids` command, but `pip show pyramids` finds version 0.0.1:** the other project from PyPI is installed,
  which has a module of the same name. Ask to remove it with `pip uninstall pyramids`, then install `pyramids-core`.
- **A version older than the one in `../../.claude-plugin/plugin.json`,** seen from the folder of this page: the skills
  may not fit. Tell the user, and offer to upgrade.
- **`require the pyramids-lazy backend, which is not installed`:** the command computes in chunks. Install
  `pyramids-lazy`, which is a package of its own.
- **`Install with one of:`, with `pyramids-core[...]` in the next line:** an extra is missing. Install the extra that
  the message names.

## 3. Check Python

pyramids needs Python 3.11 or newer: `python --version`. If there is none, or only an older one, offer
[uv](https://docs.astral.sh/uv/getting-started/installation/), which brings its own Python, or link the
[Python downloads](https://www.python.org/downloads/). Let the user install either of them.

## 4. Ask, then install

Take the first row that fits:

| The project has | Command |
|---|---|
| `uv.lock` | `uv add pyramids-core` |
| `pixi.toml`, or `[tool.pixi]` in `pyproject.toml` | `pixi add --pypi pyramids-core` |
| `.venv` or an active environment, and uv is there | `uv pip install --python .venv --upgrade pyramids-core` |
| The same, without uv | `.venv/bin/python -m pip install --upgrade pyramids-core` |
| No environment, or only conda's `base` | `uv venv --python 3.12` or `python3 -m venv .venv`, then as for `.venv` |

`.venv` stands for the folder of the environment: write `venv` or the path in `VIRTUAL_ENV` or `CONDA_PREFIX` where it
has another name.

- **Do not install into the `.venv` of a uv project directly.** The next `uv sync` removes it again.
- **A pixi project needs Python first.** If it has none yet, run `pixi add python` before.
- **With an extra:** write `"pyramids-core[viz]"` in place of `pyramids-core`. The extras are `viz` for plots, `stac`
  for STAC catalogs and `parquet` for GeoParquet. Add only what this request needs.
- **`pyramids-lazy`** is installed like `pyramids-core`, with its own name in the command.
- **To upgrade in a uv project:** `uv add --upgrade-package pyramids-core pyramids-core`. With pixi:
  `pixi upgrade pyramids-core`.
- The download has 30 to 50 MB. It brings GDAL, so the computer needs no GDAL of its own.

## 5. Check again

Repeat step 2. Then tell the user the version, and which environment has it. If this was part of another request, go on
with that request.
