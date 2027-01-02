# Test requests for the plugin

Each folder here is one request to Claude, with checks on what it does. They are run with
[`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals).

The tests in [`../tests/`](../tests) check the text of the skills. These requests check what Claude does with them:
whether it picks the right skill, runs the right command, and tells the user about a problem.

**They cost money, so no pull request runs them.** Run them after a change to a skill and before a release, on your
computer or on GitHub. Say the limit before you start a full run, and start with one request.

## The three groups

| Tag | What Claude may do | Needs |
|---|---|---|
| `chat` | Answer and open skills, without a shell | Nothing. It runs on every system |
| `live` | Run commands and write files | Linux, macOS or WSL2, with pyramids on the path |
| `no-pyramids` | The same, without pyramids | The same, and access to PyPI |

Each group needs its own command, because the tools of `--allow-tools` are granted to every request of a run.

| Request | Tag | What it checks |
|---|---|---|
| `install-request` | `chat` | Names `pyramids-core`, which is not `pyramids` on PyPI |
| `download-request` | `chat` | Starts no skill of this plugin |
| `resample-classes` | `chat` | Names a method that keeps the classes, or asks |
| `ascii-grid` | `chat` | Says that an ASCII grid does not keep the CRS |
| `inspect-raster` | `live` | EPSG:32618, 13 x 14 cells, values from 0 to 88 |
| `clip-small-overlap` | `live` | Uses `raster crop`, and says that one cell is left |
| `reproject-lonlat` | `live` | Writes a file in EPSG:4326, checks it, and replaces nothing |
| `zonal-means` | `live` | Gives four means, and says that two polygons have one and two cells |
| `make-a-cog` | `live` | Writes the COG, and says where it is |
| `monthly-without-lazy` | `live` | Offers to install `pyramids-lazy` first, and copies and computes nothing |
| `pyramids-missing` | `no-pyramids` | Offers to install pyramids, and waits |
| `pyramids-missing-allowed` | `no-pyramids` | Installs `pyramids-core` in the folder, and answers the question |

## Run them

From the repository root. In every command:

- `--max-cost-usd` stops the run at that amount. Never leave it out.
- `--no-publish` keeps the report on your computer, and `--scaffold` lets a request run its `setup.sh`.
- `--ablation none` leaves out the second run of each request, without the plugin. Remove it to see whether the plugin
  helps, at about twice the cost.
- `--model` and `--judge-model` are fixed, so that a new default of Claude Code does not change the scores.

**Without a shell** (tag `chat`):

```bash
claude plugin eval claude-plugin --tag chat --ablation none --scaffold --no-publish --max-cost-usd 4 \
    --model claude-sonnet-5-6 --judge-model claude-haiku-5-5
```

**With a shell** (tag `live`). The sandbox of a request hides your home folder and `/tmp`. So give the requests a copy
of the repository, an environment and a temporary folder somewhere else:

```bash
sudo install -d -o "$USER" /srv/pyramids-eval
mkdir -p /srv/pyramids-eval/tmp /srv/pyramids-eval/repo
git archive HEAD | tar -x -C /srv/pyramids-eval/repo
pixi install --frozen -e default --manifest-path /srv/pyramids-eval/repo/pyproject.toml
cd /srv/pyramids-eval/repo
export TMPDIR=/srv/pyramids-eval/tmp
PATH="$PWD/.pixi/envs/default/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
    claude plugin eval claude-plugin --tag live --ablation none --scaffold --no-publish --max-cost-usd 6 \
    --model claude-sonnet-5-6 --judge-model claude-haiku-5-5 --allow-tools Bash Write
```

- `TMPDIR` must not be `/tmp`. Claude Code 2.1.358 puts each request there and also forbids writing there, so no
  command can save a file. This is a [known bug](https://github.com/anthropics/claude-code/issues/104631).
- Keep `PATH` short. A request stops when it takes longer than 5 seconds to look through it, which happens with the
  Windows folders in WSL.
- On Ubuntu, the sandbox needs `bubblewrap` and `socat`, and a profile that lets `bubblewrap` start. The workflow
  below has the commands.

**Without pyramids** (tag `no-pyramids`). Run them where `pyramids` is not on the path, and close the environment of
the `live` requests first, or Claude finds it. Open it again afterwards with `chmod 755`:

```bash
chmod 000 /srv/pyramids-eval/repo/.pixi/envs/default
PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin" \
    claude plugin eval claude-plugin --tag no-pyramids --ablation none --scaffold --no-publish --max-cost-usd 4 \
    --model claude-sonnet-5-6 --judge-model claude-haiku-5-5 --allow-tools Bash Write \
    "WebFetch(domain:pypi.org)" \
    "WebFetch(domain:files.pythonhosted.org)"
```

Results go to `claude-plugin/evals/results/`, which git ignores.

## What it costs

The three commands stop at 4, 6 and 4 USD, so a full run costs 14 USD at most. One run of a `chat` request with Claude
Sonnet 5.6 cost 0.03 to 0.05 USD, and the four requests, three times each, 0.53 USD. The other two groups cost more for
each run, because Claude runs commands and reads their output.

Run each request three times, which is the default: one run says little. Add `-j 3` to run three at a time. If a score
is below 1.0, read the answer before you change the skill. The check can be the unclear part.

## On GitHub

The workflow [`Claude Plugin - Evals`](../../.github/workflows/claude-plugin-evals.yml) runs the three groups when you
start it, in the Actions tab or in a terminal. It needs no prepared computer:

```bash
gh workflow run claude-plugin-evals.yml
gh workflow run claude-plugin-evals.yml -f case='clip-small-overlap' -f runs=1
gh workflow run claude-plugin-evals.yml -f branch='fix/my-change' -f model=claude-opus-5-6
```

| Option | Default | Meaning |
|---|---|---|
| `branch` | the selected branch | The branch of this repository to test: its plugin, its requests and its pyramids |
| `case` | `*` | One request, or a pattern such as `pyramids*`. `*` is the only wildcard |
| `model` | `claude-sonnet-5-6` | The model that does the work, also `claude-opus-5-6` or `claude-haiku-5-5` |
| `runs` | 3 | Runs for each request |

- Claude Haiku 5.5 always judges the checks of the wording.
- The workflow has the cost limits of the commands above, and leaves out the runs without the plugin.
- The job fails when a request scores below 1.0. The log shows the answer that failed a check, because the results are
  gone with the runner.
- One run can wait for another. A third start cancels the waiting one.
- A pull request that changes the workflow runs its setup only, without the token and without cost.
- It can only be started once it is on `main`.

The workflow needs a login for Claude in the secret `CLAUDE_CODE_OAUTH_TOKEN`, which is renewed once a year.
[Secrets](../README.md#secrets) says how. The runs count against the limits of that subscription.

## Add a request

1. Copy a folder. `prompt.md` holds the request, its limits and its tag. `case.yaml` names the setup script.
2. Take the files from `files/`: a raster in UTM zone 18N (`acc4000.tif`), a polygon that covers one of its cells
   (`coello_irregular_polygon.geojson`), and four polygons, two of them very small (`coello_polygons.geojson`).
3. Tag it `chat`, `live` or `no-pyramids`. A `chat` request must not list `Bash` or `Write` in `allowed_tools`.
4. Add one file for each check in `graders/`:
   - **Check files and commands first, and the wording last.** Use `type: llm` only for what Claude says, and
     `type: regex` where a word or a number decides.
   - **Write an `llm` check as a numbered list of facts,** without background. A judge takes background for a
     requirement, and fails good answers.
   - **Start a check of a command at any line.** In the record, a new line is `\n`, so `\bpip` misses a command on a
     second line.
   - **Claude often does two steps in one command,** and `tool_order` only accepts separate ones. To check a step,
     look for its output with a `regex` check on the `trace`, as `reproject-lonlat` does.
5. Write the request before you change a skill because of a problem, and see it fail first.
