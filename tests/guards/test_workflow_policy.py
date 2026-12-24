"""Guard five workflow policies that nothing else can enforce from inside the test suite.

All five are CI configuration with no importable unit, so these are assertions rather than a test
module -- each one fails if the change that introduced it is reverted.

1. `pypi-install-test.yml` must never become a release gate. It installs the ALREADY-PUBLISHED
   package from PyPI, so it reports on a release that has already happened; wiring it to
   `pull_request` or `push` would let a PyPI outage, or an upstream dependency with no wheel for
   one interpreter, block a PR or a release. That is the opposite of its purpose (#1789), and the
   mistake is a one-line edit away.

2. `.github/workflows` must stay statically linted. `actionlint` type-checks `${{ }}` expressions
   against the objects they index, which is how the dead `matrix.extra.extra_pip` branch in
   `pure-wheel-test.yml` was found -- a read of a property no matrix row defined, invisible to YAML
   linting and to every test here (#1790). Dropping the hook silently restores that blind spot.

3. The jobs that push with the checkout credential must keep it. zizmor's `artipacked` audit now
   enforces `persist-credentials: false` on the checkouts that should drop it, but it is blind to the
   inverse -- a pushing job that wrongly drops the credential looks clean to it while its push breaks
   (the #1805 defect). This guard holds that inverse: the two gh-pages deploy jobs and
   `github-release.yml`'s `prepare` / `release` must not have `persist-credentials: false` (#1794,
   #1806).

4. `benchmarks.yml` must run after the bundle via `workflow_run`, gated on the bundle having
   succeeded AND on it having built THIS repository's default branch. The `workflow_run` chain is the only
   automatic sampling -- the nightly cron was dropped in #1837 once the chain covered every merge to
   `main` and every release -- so without the trigger a build leaves no benchmark datapoint. The two
   three parts of the gate guard different mistakes, none implying the others: `workflow_run` fires
   on `completed` regardless of outcome, so without `conclusion == 'success'` a failed bundle starts
   a run with nothing fresh to measure (#1821); the bundle also runs on `pull_request`, so without
   the `head_branch` check a green PR bundle starts a run that publishes history to `gh-pages`; and
   branch names are not unique across forks, so without `head_repository.full_name ==
   github.repository` a fork PR on a branch of its own called `main` passes the branch check anyway
   (#1865).

5. `pure-wheel-test.yml` must check out the COMMIT that triggered it, not the branch. On a push
   `github.ref` is `refs/heads/main`, a moving pointer, so `actions/checkout` resolves it to
   whatever main's tip is when each JOB starts -- jobs in one run then test different trees and the
   run's result stops describing its own commit. The slow macOS legs drifted furthest, which made a
   repo-wide break read as macOS-only and attributed it to a commit whose tree lacked the failing
   test entirely. Both spellings type-check under `actionlint` and lint clean as YAML, so a revert
   of this single token is invisible to every other check, and the workflow has no `pull_request`
   trigger to catch it before merge.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

# Pure text/YAML inspection of committed config -- no osgeo, no built wheel -- so this belongs in
# the `core` selection alongside the other CI-wiring guards.
pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PYPI_INSTALL_TEST = _REPO_ROOT / ".github" / "workflows" / "pypi-install-test.yml"
_PURE_WHEEL_TEST = _REPO_ROOT / ".github" / "workflows" / "pure-wheel-test.yml"
_BENCHMARKS = _REPO_ROOT / ".github" / "workflows" / "benchmarks.yml"
_PRE_COMMIT = _REPO_ROOT / ".pre-commit-config.yaml"
_LINT_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "lint.yml"
_TAGGED_REV = re.compile(r"^v\d+\.\d+\.\d+$")

# pure-wheel-test.yml carries the `# python-matrix` marker on a `python-version: [...]` line, so
# its set is directly comparable to this workflow's rows. tests.yml and pip-audit.yml tag pixi
# env names (py311...) instead, which would need translating.
_TESTS_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "tests.yml"
_CODECOV = _REPO_ROOT / "codecov.yml"
_MARKER_WORKFLOW = _PURE_WHEEL_TEST
_MARKER_SOURCE = _MARKER_WORKFLOW.read_text(encoding="utf-8")


def _triggers(workflow: Path) -> dict:
    """Return a workflow's `on:` block.

    PyYAML resolves the bare key `on` to the boolean `True` (YAML 1.1), so the block is looked up
    under both spellings rather than whichever one this PyYAML happens to produce.

    Args:
        workflow: The workflow file to read.

    Returns:
        The mapping of trigger name to its configuration.
    """
    parsed = yaml.safe_load(workflow.read_text(encoding="utf-8"))
    block = parsed.get("on", parsed.get(True))
    assert isinstance(block, dict), (
        f"{workflow.name} has no mapping `on:` block, got {block!r}"
    )
    return block


def _commands(script: str) -> str:
    """Return a `run:` script's executable lines, comment-only lines dropped.

    These scripts explain the flags they pass -- "`--only-binary=:all:` forbids an sdist
    fallback ..." sits directly above the install -- so a substring check over the raw script
    matches the comment and passes even when the flag has been deleted from the command. That is
    a real escape this guard let through once; strip the prose before asserting.

    Args:
        script: The step's `run:` block.

    Returns:
        The executable lines, newline-joined.
    """
    return "\n".join(
        line for line in script.splitlines() if not line.lstrip().startswith("#")
    )


class TestThePyPIInstallTestIsNeverAReleaseGate:
    """#1789's central constraint: it runs after the fact, so it can never block anything."""

    def test_it_runs_only_after_the_bundle_or_on_a_manual_dispatch(self):
        """`push` or `pull_request` here would gate a PR on the state of a published artifact.

        Test scenario:
            It is chained to the bundle (`workflow_run`), which fires only after that workflow has
            already finished, so it can report on a publish without ever being able to block one.
        """
        triggers = set(_triggers(_PYPI_INSTALL_TEST))

        assert {"workflow_run", "workflow_dispatch"} <= triggers, (
            f"pypi-install-test.yml must declare both `workflow_run` (so it fires when the bundle "
            f"finishes) and `workflow_dispatch` (so it can be run by hand); it declares "
            f"{sorted(triggers)}"
        )
        gating = triggers & {
            "push",
            "pull_request",
            "pull_request_target",
            "merge_group",
            # `workflow_call` is gating by proxy: it lets a caller -- github-release.yml already
            # calls pure-wheel-test.yml this way -- put this job on a release path.
            "workflow_call",
        }
        assert not gating, (
            f"pypi-install-test.yml declares {sorted(gating)}, which makes it a gate on work that "
            f"has nothing to do with it: it installs the ALREADY-PUBLISHED package, so a PyPI "
            f"outage or a dependency missing one interpreter's wheel would block a PR or a "
            f"release (#1789)"
        )

    def test_it_skips_a_bundle_run_that_failed(self):
        """A failed bundle published nothing, so testing it reports a red that is already known.

        Test scenario:
            `workflow_run` fires on `completed` regardless of outcome, and 0.86.0's bundle run is
            the exact case: it failed, so there was nothing on PyPI to install. Without this gate
            the job would fail on every failed bundle and bury the real signal.
        """
        parsed = yaml.safe_load(_PYPI_INSTALL_TEST.read_text(encoding="utf-8"))
        guards = [
            " ".join(str(job["if"]).split())
            for job in parsed["jobs"].values()
            if "if" in job
        ]

        assert guards, (
            "no job-level `if:` in pypi-install-test.yml -- nothing gates the trigger"
        )
        for guard in guards:
            assert "workflow_run.conclusion == 'success'" in guard, (
                f"this job does not require the upstream bundle run to have succeeded, so it will "
                f"try to install a release that was never published (#1789): {guard}"
            )

    def test_the_install_forbids_an_sdist_fallback(self):
        """Without `--only-binary=:all:` pip builds the sdist, hiding the missing wheel.

        Test scenario:
            Asserted against the step's `run:` script, not the file text. The flag is also named in
            the header comment explaining why it matters, so a whole-file substring check passes
            even when the flag has been deleted from the command -- which is exactly the regression
            this is here to catch.
        """
        parsed = yaml.safe_load(_PYPI_INSTALL_TEST.read_text(encoding="utf-8"))
        scripts = [
            _commands(step["run"])
            for job in parsed["jobs"].values()
            for step in job["steps"]
            if "run" in step and "pip install" in _commands(step["run"])
        ]

        assert scripts, (
            "pypi-install-test.yml has no step whose `run:` script calls `pip install`"
        )
        for script in scripts:
            assert "--only-binary=:all:" in script, (
                f"this install step omits `--only-binary=:all:`, so pip falls back to building the "
                f"sdist and a release that published no wheel for an interpreter passes by "
                f"compiling from source -- which is not what a user gets (#1789):\n{script}"
            )


class TestWorkflowsStayStaticallyLinted:
    """The hook is the only thing that reads `${{ }}` expressions against their own types."""

    def test_the_actionlint_hook_is_wired_at_a_pinned_rev(self):
        """A floating or absent `actionlint` restores the blind spot that hid `extra_pip`."""
        config = yaml.safe_load(_PRE_COMMIT.read_text(encoding="utf-8"))
        # Scanned as a list, not keyed into a dict: this config has several `- repo: local`
        # blocks, and a dict keyed on `repo` would silently keep only the last of them.
        matching = [
            repo
            for repo in config["repos"]
            if repo["repo"] == "https://github.com/rhysd/actionlint"
        ]
        actionlint = matching[0] if matching else None

        assert actionlint is not None, (
            "the actionlint hook is gone from .pre-commit-config.yaml. Nothing else type-checks "
            "`${{ }}` expressions in .github/workflows -- that is how the dead "
            "`matrix.extra.extra_pip` read was found (#1790)"
        )
        assert _TAGGED_REV.match(actionlint["rev"]), (
            f"actionlint must be pinned to a vX.Y.Z tag so the hook's verdict is reproducible, "
            f"got {actionlint['rev']!r}"
        )
        # The `-shellcheck=`/`-pyflakes=` form disables actionlint's external linters. They are
        # deliberately ON: the inline `run:` shell in workflow YAML is a surface the repo's own
        # shellcheck hook never sees (it is `types: [shell]`, so `.sh` files only), and it was
        # unlinted until the findings behind this assertion were fixed. Turning them off again
        # silently un-lints it.
        # Matched on the flag NAME, with leading dashes stripped: actionlint is a Go binary and
        # Go's `flag` package treats `-shellcheck=` and `--shellcheck=` identically, so checking
        # only the single-dash spelling would miss the double-dash one that disables it just as
        # effectively.
        disabled = [
            arg
            for hook in actionlint["hooks"]
            for arg in hook.get("args", [])
            if arg.lstrip("-").split("=")[0] in {"shellcheck", "pyflakes"}
            and arg.endswith("=")
        ]
        assert not disabled, (
            f"the actionlint hook disables its external linters via {disabled}. That un-lints the "
            f"inline `run:` shell in workflow YAML, which nothing else checks -- the repo's own "
            f"shellcheck hook is `types: [shell]` and never reads a .yml (#1790)"
        )
        ids = [hook["id"] for hook in actionlint["hooks"]]
        assert "actionlint" in ids, (
            f"the actionlint repo is wired with no actionlint hook: {ids}"
        )

    def test_ci_is_not_told_to_skip_the_actionlint_hook(self):
        """A hook in the config that CI skips is a hook that enforces nothing.

        Test scenario:
            `lint.yml` passes `SKIP` to `pre-commit run --all-files`, and it already neuters six
            hooks there for legitimate reasons. Appending `actionlint` to that list is the cheapest
            way to make a red workflow-lint gate go green, and it would leave the assertion above
            passing -- the hook would still be configured, just never run. So the two have to be
            checked separately.
        """
        text = _LINT_WORKFLOW.read_text(encoding="utf-8")
        skipped: set[str] = set()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("SKIP:"):
                skipped |= {
                    name.strip() for name in stripped.split(":", 1)[1].split(",")
                }

        assert skipped, (
            "no SKIP: line found in lint.yml -- this guard needs to follow it"
        )
        assert "actionlint" not in skipped, (
            f"lint.yml's SKIP list disables the actionlint hook: {sorted(skipped)}. The hook is "
            f"then configured but never runs, so nothing checks `${{{{ }}}}` expressions in CI "
            f"(#1790)"
        )


class TestTheInstallTargetsExactlyWhatTheBundleProduced:
    """Both modes must install the version that bundle run built -- not whatever is newest."""

    def test_the_version_is_resolved_from_the_bundle_run_and_pinned(self):
        """An unpinned install on the release path is a silent false green, not a loud failure.

        Test scenario:
            PyPI's index can lag the upload by up to a minute, and this fires within seconds of the
            publish. A bare `pip install pyramids-core` would then resolve the PREVIOUS release and
            pass -- reporting the new release healthy without having touched it. A pre-release
            version fails the same way, since pip skips those by default. So the version is read
            off the `sdist` artifact the bundle run built (bundle-pypi-wheels.yml:153) and both
            installs pin it.
        """
        parsed = yaml.safe_load(_PYPI_INSTALL_TEST.read_text(encoding="utf-8"))
        steps = [step for job in parsed["jobs"].values() for step in job["steps"]]
        marker = [
            step
            for step in steps
            if "download-artifact" in step.get("uses", "")
            and step.get("with", {}).get("name") == "sdist"
        ]

        assert marker, (
            "no step downloads the `sdist` artifact, so there is nothing to resolve the released "
            "version from and the install falls back to whatever the index calls latest (#1789)"
        )
        pypi_installs = [
            _commands(step["run"])
            for step in steps
            if "run" in step
            and "pip install" in _commands(step["run"])
            and "--find-links" not in _commands(step["run"])
        ]
        assert pypi_installs, "no index install step found -- this guard must follow it"
        for script in pypi_installs:
            assert "==" in script, (
                f"this index install has no `==` pin, so it resolves whatever the index calls "
                f"latest and can pass against the previous release:\n{script}"
            )
            assert "VERSION" in script, (
                f"this index install pins a version but not the one resolved from the bundle's "
                f"sdist, so the two modes can disagree about what was tested:\n{script}"
            )

    def test_the_artifact_install_cannot_reach_the_index(self):
        """Artifact mode must not be able to resolve the same version off PyPI instead.

        Test scenario:
            When the bundle was not triggered by `workflow_run` it publishes nothing and leaves the
            wheels as run artifacts, so this workflow installs from those. Without `--no-index`,
            pip sees both the downloaded directory and PyPI as candidate sources for the same
            version -- and if it picks PyPI, the mode silently tests the previous release instead
            of the wheels that run just built, which is the opposite of what it exists for.
        """
        parsed = yaml.safe_load(_PYPI_INSTALL_TEST.read_text(encoding="utf-8"))
        artifact_installs = [
            _commands(step["run"])
            for job in parsed["jobs"].values()
            for step in job["steps"]
            if "run" in step and "--find-links" in _commands(step["run"])
        ]

        assert artifact_installs, (
            "no step installs with `--find-links`, so nothing installs the bundle run's own "
            "wheels -- the artifact mode is gone (#1789)"
        )
        for script in artifact_installs:
            assert "--no-index" in script, (
                f"this `--find-links` install omits `--no-index`, so pip may resolve the same "
                f"version from PyPI instead of the wheels the bundle run just built:\n{script}"
            )


class TestThePyPIInstallMatrixTracksTheRepoPythonSet:
    """The published artifact must be checked on exactly the interpreters the repo supports."""

    def test_its_python_set_equals_the_python_matrix_set(self):
        """Drift here is invisible: a dropped or added minor leaves this workflow behind.

        Test scenario:
            `test_wheel_matrix_invariants.py` pins every CI matrix tagged `# python-matrix` to the
            set the wheels build for, but it scans for that marker on a single line listing the
            minors. `pypi-install-test.yml` uses an `include:` matrix -- one row per OS/Python, to
            avoid a 15-row cross-product -- which cannot carry that marker, so it sits outside that
            guard. This asserts the same invariant in the shape this workflow actually has.
        """
        parsed = yaml.safe_load(_PYPI_INSTALL_TEST.read_text(encoding="utf-8"))
        jobs = list(parsed["jobs"].values())
        assert len(jobs) == 1, (
            f"pypi-install-test.yml has {len(jobs)} jobs; this guard reads the matrix off the "
            f"single one and needs teaching which to use"
        )
        rows = jobs[0]["strategy"]["matrix"]["include"]
        ours = {str(row["python-version"]) for row in rows}

        marked = re.findall(r"^.*#\s*python-matrix\s*$", _MARKER_SOURCE, re.M)
        assert marked, (
            f"no `# python-matrix` line found in {_MARKER_WORKFLOW.name} -- this guard reads the "
            f"repo's supported set from there"
        )
        expected = set(re.findall(r"3\.\d+", marked[0]))

        assert ours == expected, (
            f"pypi-install-test.yml installs on {sorted(ours)} but {_MARKER_WORKFLOW.name}'s "
            f"`# python-matrix` set is {sorted(expected)}. The published artifact must be checked "
            f"on exactly the interpreters this repo supports"
        )


class TestPushingJobsKeepTheirCredential:
    """The jobs that push with the checkout credential must not have it stripped.

    `actions/checkout` persists the job token in `.git/config` by default, and zizmor's `artipacked`
    audit now enforces `persist-credentials: false` on the checkouts that should drop it. zizmor
    cannot see the *inverse* mistake, though: a job that pushes with the credential (a `git push`, a
    deploy action) and then has `persist-credentials: false` added to it looks clean to `artipacked`
    while its push silently breaks. That is exactly the #1805 defect. This guard holds the line zizmor
    cannot -- the four pushing jobs keep their credential (#1794, #1806). CI config with no importable
    unit, so it is an assertion that fails if the hardening is reverted.
    """

    # The only checkouts allowed to keep the credential: the two mkdocs deploy jobs push `gh-pages`
    # with it, and github-release's `prepare` / `release` push the new branch and the bump/tag with
    # it. `persist-credentials: false` on any of them breaks the push. Keyed by (workflow name, job id).
    _CREDENTIALED = {
        ("github-pages-mkdocs.yml", "deploy-main"),
        ("github-pages-mkdocs.yml", "deploy-release"),
        ("github-release.yml", "prepare"),
        ("github-release.yml", "release"),
    }

    @staticmethod
    def _checkout_steps() -> list[tuple[str, str, dict]]:
        """Return `(workflow_name, job_id, with_block)` for every actions/checkout step on disk."""
        found: list[tuple[str, str, dict]] = []
        workflows_dir = _REPO_ROOT / ".github" / "workflows"
        for workflow in sorted(
            [*workflows_dir.glob("*.yml"), *workflows_dir.glob("*.yaml")]
        ):
            parsed = yaml.safe_load(workflow.read_text(encoding="utf-8"))
            for job_id, job in (parsed.get("jobs") or {}).items():
                for step in job.get("steps") or []:
                    uses = step.get("uses") or "" if isinstance(step, dict) else ""
                    if uses.startswith("actions/checkout@"):
                        found.append((workflow.name, job_id, step.get("with") or {}))
        return found

    def test_the_deploy_jobs_keep_their_credential(self):
        """The allow-list must stay honest: a deploy checkout must NOT drop the credential.

        Test scenario:
            The two gh-pages deploy jobs push with the persisted credential, so `persist-credentials:
            false` on them breaks the deploy. Assert neither sets it, so the exception documents a
            real need rather than hiding a mistake.
        """
        credentialed = {
            (name, job)
            for name, job, with_block in self._checkout_steps()
            if with_block.get("persist-credentials") is not False
        }
        assert self._CREDENTIALED <= credentialed, (
            f"a deploy job on the allow-list now drops its credential: expected "
            f"{sorted(self._CREDENTIALED)} to keep it, present set is {sorted(credentialed)}"
        )


class TestBenchmarksRunAfterTheBundle:
    """#1821: the benchmark suite must fire when the bundle workflow finishes, not only on a cron."""

    def test_it_is_chained_to_the_bundle_and_keeps_its_own_triggers(self):
        """A `workflow_run` on the bundle is the whole feature; the dispatch arm must stay.

        Test scenario:
            Without the `workflow_run` trigger nothing automatic samples the suite, so a build --
            including the release path `github-release -> Bundle PyPI Wheels` -- leaves no benchmark
            datapoint. The trigger must name the bundle by its exact `name:`
            (`bundle-pypi-wheels.yml:1`) and fire on `completed`, and the `workflow_dispatch` arm
            must survive the edit so a run can still be taken by hand.

            `schedule` is deliberately NOT required. The nightly cron was dropped once the
            `workflow_run` chain covered every merge to `main` (`bundle-pypi-wheels` triggers on
            `push: branches: [main]`) and every release: it ran the same single job with the same env
            and command, so all it added was a datapoint on days nobody merged. Requiring it here
            would pin a cadence the chain already supplies. Re-adding a cron is allowed -- this
            asserts a floor, not an exact set.
        """
        block = _triggers(_BENCHMARKS)
        triggers = set(block)

        assert {"workflow_run", "workflow_dispatch"} <= triggers, (
            f"benchmarks.yml must declare `workflow_run` (so it fires when the bundle finishes) and "
            f"keep `workflow_dispatch` (so a run can be taken by hand); it declares "
            f"{sorted(triggers)} (#1821)"
        )

        workflow_run = block["workflow_run"]
        assert "Bundle PyPI Wheels" in (workflow_run.get("workflows") or []), (
            f"benchmarks.yml's `workflow_run` must list the bundle workflow by its exact name "
            f"'Bundle PyPI Wheels' (the `workflow_run.workflows` match is case-sensitive); it lists "
            f"{workflow_run.get('workflows')!r} (#1821)"
        )
        assert "completed" in (workflow_run.get("types") or []), (
            f"benchmarks.yml's `workflow_run` must fire on `completed`; its types are "
            f"{workflow_run.get('types')!r} (#1821)"
        )

    def test_it_skips_a_bundle_run_that_failed(self):
        """`workflow_run` fires on any conclusion, so a failed bundle must not start a benchmark run.

        Test scenario:
            A failed or cancelled bundle produced nothing fresh to measure, yet `workflow_run` fires
            on `completed` regardless of outcome. The benchmark job must gate on the upstream run
            having succeeded, while still running unconditionally for its own `schedule` /
            `workflow_dispatch` events.
        """
        parsed = yaml.safe_load(_BENCHMARKS.read_text(encoding="utf-8"))
        guards = [
            " ".join(str(job["if"]).split())
            for job in parsed["jobs"].values()
            if "if" in job
        ]

        assert guards, (
            "no job-level `if:` in benchmarks.yml -- nothing gates the `workflow_run` trigger, so a "
            "failed bundle run would start a benchmark run with nothing fresh to measure (#1821)"
        )
        for guard in guards:
            assert "workflow_run.conclusion == 'success'" in guard, (
                f"this benchmark job does not require the upstream bundle run to have succeeded, so "
                f"a failed or cancelled bundle still starts a benchmark run (#1821): {guard}"
            )

    def test_it_runs_only_for_the_default_branch(self):
        """A green bundle is not enough -- it must also have been building the default branch.

        Test scenario:
            `bundle-pypi-wheels.yml` also runs on `pull_request` (path-filtered), and such a run can
            finish green, which satisfies the conclusion gate above on its own. Benchmarks are
            deliberately not pull-request work: the job pushes history to `gh-pages`, and absolute
            milliseconds off a shared runner are not comparable anyway. So the branch has to be part
            of the gate, not the conclusion alone (#1865).

            Both paths that should reach this job still do, because in each the bundle's own
            `head_branch` is the default branch: the merge path triggers on
            `push: branches: [main]`, and the release path triggers on `workflow_run` of
            `github-release`, which is dispatched on `main`.
        """
        parsed = yaml.safe_load(_BENCHMARKS.read_text(encoding="utf-8"))
        guards = [
            " ".join(str(job["if"]).split())
            for job in parsed["jobs"].values()
            if "if" in job
        ]

        assert guards, (
            "no job-level `if:` in benchmarks.yml -- nothing restricts the `workflow_run` trigger "
            "to the default branch, so a green pull-request bundle starts a benchmark run (#1865)"
        )
        for guard in guards:
            assert "workflow_run.head_branch" in guard, (
                f"this benchmark job does not inspect the upstream run's `head_branch`, so a green "
                f"bundle built for a pull request still starts a benchmark run that publishes to "
                f"gh-pages (#1865): {guard}"
            )
            assert "default_branch" in guard, (
                f"this benchmark job compares `head_branch` against something other than "
                f"`github.event.repository.default_branch`. Compare against the repository's own "
                f"default branch rather than hardcoding a name, as prune-caches.yml does "
                f"(#1865): {guard}"
            )
            assert "head_repository.full_name == github.repository" in guard, (
                f"this benchmark job gates on the branch NAME alone, so a fork pull request whose "
                f"head branch is itself called `main` satisfies it. Add the repository check the "
                f"three sibling workflow_run consumers already use -- "
                f"`github.event.workflow_run.head_repository.full_name == github.repository` "
                f"(bundle-pypi-wheels.yml, docker-release.yml, github-pages-mkdocs.yml) -- which is "
                f"also what this workflow's own zizmor-ignore comment claims it does "
                f"(#1865): {guard}"
            )


class TestTheWheelTestChecksOutTheTriggeringCommit:
    """`pure-wheel-test.yml` must resolve its checkouts to `github.sha`, never `github.ref`.

    On a push `github.ref` is `refs/heads/main` -- a moving pointer, not the pushed commit -- so
    `actions/checkout` gives each job whatever main's tip is at the moment that job starts. Jobs in
    one run then build and test different trees, and the run stops describing the commit it is
    attributed to. Both spellings are valid expressions, so `actionlint` and YAML linting accept the
    revert silently, and the workflow never runs on `pull_request`, so nothing would catch it before
    merge. CI config with no importable unit, so it is an assertion that fails if the fix is reverted.
    """

    @staticmethod
    def _checkout_refs() -> list[str]:
        """Return the `with.ref` expression of every actions/checkout step in pure-wheel-test.yml."""
        parsed = yaml.safe_load(_PURE_WHEEL_TEST.read_text(encoding="utf-8"))
        refs: list[str] = []
        for job in (parsed.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                uses = step.get("uses") or "" if isinstance(step, dict) else ""
                if uses.startswith("actions/checkout@"):
                    refs.append((step.get("with") or {}).get("ref", ""))
        return refs

    def test_every_checkout_pins_the_triggering_sha(self):
        """Each checkout `ref:` falls back to `github.sha`, so one run tests exactly one tree.

        Test scenario:
            Parse every `actions/checkout` step in the workflow and assert its `ref:` names
            `github.sha` and not the moving `github.ref`. Reverting either token on any of the three
            checkouts fails this.
        """
        refs = self._checkout_refs()
        assert refs, (
            "no actions/checkout step found in pure-wheel-test.yml -- has it been renamed?"
        )
        drifting = [r for r in refs if "github.ref" in r or "github.sha" not in r]
        assert not drifting, (
            f"every actions/checkout in pure-wheel-test.yml must fall back to `github.sha` so all "
            f"jobs in a run test the triggering commit; `github.ref` is `refs/heads/main` on a push "
            f"and resolves per-job to main's tip at job start, so one run tests several trees. "
            f"Offending ref expressions: {drifting}"
        )


class TestMacOSRunsOnMainButNotOnPullRequests:
    """tests.yml spends its macOS runners on `main`, not on every pull request.

    macOS is the scarcest hosted runner and `tests.yml` asks for 12 of them per run -- 5 from
    `main-package` (one per python env) and 7 from `extras-package` (one per target). Running
    them on `pull_request` as well as `push` doubled that for no extra signal on most PRs, so
    the `os` list is resolved from the event: ubuntu + windows on a pull request, and those two
    plus `macos-15` on a push to main.

    This has to be done by making the LIST event-dependent, because GitHub does not accept an
    `if:` on a matrix row -- the row either exists or it does not. That makes the expression
    itself the thing to guard: a plain `os: [...]` list cannot express the distinction, so
    reverting to one silently restores 12 macOS jobs per pull request.
    """

    @staticmethod
    def _os_expressions() -> dict[str, object]:
        """Return `{job name: the raw `os` matrix value}` for every job that declares one.

        The return type is deliberately `object`, not `str`: a static YAML list parses as a `list`,
        and catching exactly that is what the assertions below exist for.
        """
        parsed = yaml.safe_load(_TESTS_WORKFLOW.read_text(encoding="utf-8"))
        matrices = {
            name: job.get("strategy", {}).get("matrix", {})
            for name, job in parsed["jobs"].items()
        }
        found = {
            name: matrix["os"]
            for name, matrix in matrices.items()
            if isinstance(matrix, dict) and "os" in matrix
        }
        assert found, (
            "no job in tests.yml declares `strategy.matrix.os`. If the matrices were "
            "restructured, point this guard at their replacement rather than deleting it."
        )
        return found

    def test_every_os_matrix_is_resolved_from_the_event(self):
        """Each `os` matrix is an expression keyed on `github.event_name`, not a static list."""
        for job, expression in self._os_expressions().items():
            assert isinstance(expression, str), (
                f"tests.yml's `{job}` declares a static `os` list ({expression!r}). A static list "
                f"cannot exclude macOS on pull requests -- GitHub takes no `if:` on a matrix row -- "
                f"so this restores the macOS jobs on every PR. Resolve it from "
                f"`github.event_name` instead."
            )
            assert "github.event_name == 'pull_request'" in expression, (
                f"tests.yml's `{job}` builds `os` from an expression that does not test "
                f"`github.event_name == 'pull_request'`, so it cannot be distinguishing pull "
                f"requests from pushes to main. Expression: {expression}"
            )

    @staticmethod
    def _arms(job: str, expression: object) -> tuple[list[str], list[str]]:
        """Split one `os` expression into its (pull-request, push-to-main) runner lists."""
        assert isinstance(expression, str), (
            f"tests.yml's `{job}` declares a static `os` list ({expression!r}), so macOS runs on "
            f"pull requests again. GitHub takes no `if:` on a matrix row, so the list itself must "
            f"be resolved from `github.event_name`."
        )
        arms = re.findall(r"'(\[[^']*\])'", expression)
        assert len(arms) == 2, (
            f"tests.yml's `{job}` `os` expression does not hold exactly two JSON array literals "
            f"(pull-request arm, then push arm); got {len(arms)}: {expression}"
        )
        pull_request_arm, push_arm = (yaml.safe_load(arm) for arm in arms)
        return pull_request_arm, push_arm

    def test_macos_is_absent_on_pull_requests_and_present_on_main(self):
        """The pull-request arm carries no macOS runner; the push-to-main arm carries it."""
        for job, expression in self._os_expressions().items():
            pull_request_arm, push_arm = self._arms(job, expression)
            assert not [runner for runner in pull_request_arm if "macos" in runner], (
                f"tests.yml's `{job}` still schedules macOS on pull requests "
                f"({pull_request_arm}). That is the cost this guard exists to hold down."
            )
            assert [runner for runner in push_arm if "macos" in runner], (
                f"tests.yml's `{job}` no longer schedules macOS on pushes to main ({push_arm}). "
                f"macOS has produced platform-specific failures here (PROJ returns ~1e-11 rather "
                f"than 0.0 for a zero-length geodesic), so main must still cover it."
            )

    def test_only_macos_differs_between_the_two_arms(self):
        """The arms are identical once macOS is removed -- the event gates macOS and nothing else."""
        for job, expression in self._os_expressions().items():
            pull_request_arm, push_arm = self._arms(job, expression)
            without_macos = [runner for runner in push_arm if "macos" not in runner]
            assert pull_request_arm == without_macos, (
                f"tests.yml's `{job}` pull-request arm is not the push arm minus macOS: "
                f"{pull_request_arm} vs {without_macos}. Only macOS may be event-gated -- a PR "
                f"must still run every other platform."
            )


class TestCodecovCanReachItsUploadCount:
    """`codecov.yml`'s `after_n_builds` stays reachable on the smallest matrix that runs.

    Codecov holds its `project` and `patch` statuses back until `after_n_builds` coverage uploads
    arrive, and `tests.yml` uploads exactly once per matrix cell from two jobs. If the number
    exceeds the cells a run produces, the uploads never reach it and the statuses are simply never
    posted -- nothing turns red, the checks just stop appearing. codecov.yml says this in its own
    comment ("wait forever (never enough uploads arrive)"), and the number has already been
    corrected once when the matrix grew.

    Making the `os` list event-dependent reintroduced exactly that hazard: a pull request now
    produces fewer cells than a push, so the count has to fit the PULL-REQUEST arm, which is the
    smaller of the two.
    """

    @staticmethod
    def _uploads_per_event() -> dict[str, int]:
        """Count `tests.yml`'s coverage uploads for a pull request and for a push to main."""
        parsed = yaml.safe_load(_TESTS_WORKFLOW.read_text(encoding="utf-8"))
        totals = {"pull_request": 0, "push": 0}
        for job in parsed["jobs"].values():
            uploads = [
                step
                for step in (job.get("steps") or [])
                if "codecov-action" in str(step.get("uses", ""))
            ]
            if not uploads:
                continue
            matrix = job.get("strategy", {}).get("matrix", {})
            if not isinstance(matrix, dict):
                continue
            rows = 1
            for key, value in matrix.items():
                if key != "os" and isinstance(value, list):
                    rows *= len(value)
            arms = re.findall(r"'(\[[^']*\])'", str(matrix.get("os", "")))
            if len(arms) == 2:
                pull_request_arm, push_arm = (yaml.safe_load(arm) for arm in arms)
            else:
                pull_request_arm = push_arm = matrix.get("os") or [None]
            totals["pull_request"] += len(pull_request_arm) * rows * len(uploads)
            totals["push"] += len(push_arm) * rows * len(uploads)
        return totals

    def test_after_n_builds_fits_the_pull_request_matrix(self):
        """The configured count is reachable on a pull request, the smaller of the two arms."""
        configured = yaml.safe_load(_CODECOV.read_text(encoding="utf-8"))["codecov"][
            "notify"
        ]["after_n_builds"]
        uploads = self._uploads_per_event()
        assert configured <= uploads["pull_request"], (
            f"codecov.yml's `after_n_builds` is {configured} but a pull-request run of tests.yml "
            f"produces only {uploads['pull_request']} coverage uploads "
            f"({uploads['push']} on a push to main). Codecov holds `project` and `patch` back until "
            f"that many arrive, so both statuses would silently never post on a pull request -- no "
            f"red check, just a missing one. Set it to at most the pull-request count."
        )

    def test_the_count_is_not_stale_against_the_push_matrix(self):
        """The count never exceeds a push-to-main run either, which is the larger arm."""
        configured = yaml.safe_load(_CODECOV.read_text(encoding="utf-8"))["codecov"][
            "notify"
        ]["after_n_builds"]
        uploads = self._uploads_per_event()
        assert configured <= uploads["push"], (
            f"codecov.yml's `after_n_builds` is {configured} but a push to main produces only "
            f"{uploads['push']} coverage uploads, so Codecov waits forever on main too."
        )
