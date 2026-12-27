"""Guard the CPython-version wheel-matrix invariants across ``pyproject.toml`` and the bundle workflow.

The set of CPython versions pyramids ships wheels for is written down in many places that must agree but
are tied together only by prose. PR #1322 (adding cp315) showed that a careful author updating most of
them still misses some, so these guards fail the moment the next version bump leaves one behind.

Every place the version set is duplicated is guarded here:

- ``[tool.cibuildwheel].build`` — the source of truth (:func:`_built_versions`).
- ``[project].classifiers`` — one ``Programming Language :: Python :: X.Y`` per built version.
- ``[tool.cibuildwheel].skip`` and the ``build-musl-wheels`` job's ``CIBW_SKIP`` — both must exclude the
  free-threaded ``cpXYt`` variant of every built version.
- the release composition gate's ``pyvers`` floor — must equal the number of built versions (kept exact so
  a release that loses a whole tag fails instead of publishing short).
- ``build-winarm64-wheels``'s ``CIBW_BUILD`` and every ``python-version:`` test/verify matrix
  (``test-wheels``, ``test-wheels-musl``, ``verify-winarm64``, ``verify-macos-x86_64``) — each must list
  every built version, minus cp311 on win_arm64 (numpy/scipy publish no cp311 ARM64 wheels).
- the two explicit ``build-musl-wheels`` ``build:`` lists — one musllinux wheel per built version per arch.

The test/verify matrices are the most important to guard: a missing *build* list fails the release
composition gate (the per-platform count would not match ``pyvers``), but a missing *test* entry has **no
backstop** — the wheel builds, the gate passes, and it publishes without ever being installed in CI.
"""

import fnmatch
import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "bundle-pypi-wheels.yml"


def _cibuildwheel() -> dict:
    """Return the ``[tool.cibuildwheel]`` table from ``pyproject.toml``."""
    with PYPROJECT.open("rb") as fh:
        return tomllib.load(fh)["tool"]["cibuildwheel"]


def _classifiers() -> set[str]:
    """Return the ``[project].classifiers`` list as a set."""
    with PYPROJECT.open("rb") as fh:
        return set(tomllib.load(fh)["project"]["classifiers"])


def _built_versions() -> list[tuple[int, int]]:
    """Return ``(major, minor)`` for every standard (non-free-threaded) CPython the build selects.

    Parses ``cp311-*`` / ``cp315-*`` style entries in ``[tool.cibuildwheel].build``; a free-threaded
    ``cp314t-*`` entry (should one ever be added) carries a ``t`` and is deliberately not matched.
    """
    versions = []
    for pattern in _cibuildwheel()["build"]:
        match = re.fullmatch(r"cp(\d)(\d+)-\*", pattern)
        if match:
            versions.append((int(match.group(1)), int(match.group(2))))
    return sorted(versions)


def _version_strings(*, drop_cp311: bool = False) -> list[str]:
    """Return built versions as ``"3.11"`` style strings, optionally without 3.11 (the win_arm64 set)."""
    return [
        f"{major}.{minor}"
        for major, minor in _built_versions()
        if not (drop_cp311 and (major, minor) == (3, 11))
    ]


def _workflow_text() -> str:
    """Return the bundle workflow as raw text (for the few regex-parsed checks)."""
    return WORKFLOW.read_text(encoding="utf-8")


def _workflow() -> dict:
    """Return the parsed bundle workflow (``on:`` becomes the YAML bool key ``True``; harmless here)."""
    return yaml.safe_load(_workflow_text())


def _job_matrix_python_versions() -> dict[str, list[str]]:
    """Map each job that declares a ``strategy.matrix.python-version`` to that list."""
    out = {}
    for name, job in _workflow()["jobs"].items():
        matrix = (job.get("strategy") or {}).get("matrix") or {}
        if isinstance(matrix, dict) and "python-version" in matrix:
            out[name] = [str(v) for v in matrix["python-version"]]
    return out


_PY_MATRIX_MARKER = "# python-matrix"
_MINOR_TOKEN = re.compile(r"(?:py3|cp3|3\.)(\d{2,})")


def _tagged_matrix_minors() -> dict[str, set[int]]:
    """Map ``file:line`` to the CPython minors on each ``# python-matrix``-tagged workflow line.

    Scans every workflow (``*.yml``) for the marker; today it lands on the three sibling
    full-support matrices (``tests.yml``, ``pip-audit.yml``, ``pure-wheel-test.yml``). The bundle
    workflow carries no marker (its matrices are checked by the other tests in this file), so it is
    not double-counted — but if one were ever tagged there it would be enforced here too. Tagged
    inline so this guard needs no hard-coded line numbers. YAML parsing drops comments, so the lines
    are read as raw text; the ``py3NN`` / ``cpNNN`` / ``3.NN`` spellings all normalise to the minor.
    """
    out: dict[str, set[int]] = {}
    for wf in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        for lineno, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), 1):
            if _PY_MATRIX_MARKER in line:
                before = line.split(_PY_MATRIX_MARKER)[0]
                out[f"{wf.name}:{lineno}"] = {
                    int(m) for m in _MINOR_TOKEN.findall(before)
                }
    return out


def test_tagged_workflow_matrices_match_built_set():
    """Every ``# python-matrix``-tagged CI matrix lists exactly the CPython set the wheels build for.

    The bundle workflow's own matrices are guarded by the other tests in this file and carry no
    marker; this scans every workflow for the marker and covers the full-support matrices in the
    sibling workflows that would otherwise drift silently — a Python added to the build but missed
    in one of them stops being tested or audited there with no other backstop.
    """
    expected = {minor for _, minor in _built_versions()}
    tagged = _tagged_matrix_minors()
    tagged_files = {loc.split(":")[0] for loc in tagged}
    missing_files = {"tests.yml", "pip-audit.yml", "pure-wheel-test.yml"} - tagged_files
    assert not missing_files, (
        f"missing a # python-matrix-tagged matrix in: {sorted(missing_files)}"
    )
    drift = {loc: sorted(got) for loc, got in tagged.items() if got != expected}
    assert not drift, (
        f"tagged matrices differ from the built CPython set {sorted(expected)}: {drift}"
    )


def test_known_versions_are_detected():
    """The build list must still parse to the expected 3.11-3.15 set (guards the parser itself)."""
    assert _built_versions() == [(3, 11), (3, 12), (3, 13), (3, 14), (3, 15)], (
        f"parsed build versions {_built_versions()} do not match the expected cp311-cp315 set; if "
        "the build list changed, update this guard and the siblings that depend on it."
    )


def test_every_built_version_has_a_trove_classifier():
    """Each CPython the wheel build targets must have a matching ``Programming Language`` classifier."""
    classifiers = _classifiers()
    missing = [
        version
        for version in _version_strings()
        if f"Programming Language :: Python :: {version}" not in classifiers
    ]
    assert not missing, (
        f"[tool.cibuildwheel].build ships wheels for Python {missing} but [project].classifiers has "
        "no matching 'Programming Language :: Python :: X.Y' entry, so PyPI would advertise the "
        "wrong supported-version ceiling."
    )


def test_release_gate_floor_matches_the_build_list():
    """The composition gate's ``pyvers`` floor must equal the number of CPython tags built."""
    match = re.search(r'\[ "\$\{pyvers\}" -lt (\d+) \]', _workflow_text())
    assert match, (
        "could not find the `pyvers` floor check in the release composition gate"
    )
    floor = int(match.group(1))
    built = len(_built_versions())
    assert floor == built, (
        f"the release composition gate floors `pyvers` at {floor} but the build list ships {built} "
        "CPython versions; a release run that loses a whole version would still pass the gate. Raise "
        "the floor to match [tool.cibuildwheel].build."
    )


def test_free_threaded_builds_are_skipped_everywhere():
    """Both ``skip`` lists (pyproject and the musl job's ``CIBW_SKIP``) must exclude every ``cpXYt``."""
    pyproject_skip = _cibuildwheel()["skip"]
    musl_skip = next(
        step["env"]["CIBW_SKIP"]
        for step in _workflow()["jobs"]["build-musl-wheels"]["steps"]
        if (step.get("env") or {}).get("CIBW_SKIP")
    ).split()
    for label, skip in (
        ("pyproject [tool.cibuildwheel].skip", pyproject_skip),
        ("build-musl-wheels CIBW_SKIP", musl_skip),
    ):
        unskipped = [
            f"cp{major}{minor}t"
            for major, minor in _built_versions()
            if not any(
                fnmatch.fnmatch(f"cp{major}{minor}t-manylinux_x86_64", pat)
                for pat in skip
            )
        ]
        assert not unskipped, (
            f"{label} does not exclude these free-threaded builds: {unskipped}. pyramids has "
            "thread-sensitive code (see test_python_abi_pin.py); exclude them with a cp31*t-* glob."
        )


def test_win_arm64_build_list_is_the_matrix_minus_cp311():
    """``build-winarm64-wheels`` ``CIBW_BUILD`` must build every CPython the matrix does except cp311."""
    match = re.search(r'CIBW_BUILD:\s*"([^"]*win_arm64[^"]*)"', _workflow_text())
    assert match, "could not find the win_arm64 CIBW_BUILD line"
    winarm = sorted(
        (int(a), int(b))
        for a, b in re.findall(r"cp(\d)(\d+)-win_arm64", match.group(1))
    )
    expected = [version for version in _built_versions() if version != (3, 11)]
    assert winarm == expected, (
        f"win_arm64 builds {winarm} but the matrix minus cp311 is {expected}; the gate's "
        "`pyvers - 1` assertion and the win_arm64 CIBW_BUILD list must move together."
    )


def test_test_and_verify_matrices_cover_every_built_version():
    """Every ``python-version:`` test/verify matrix must list each built version (minus cp311 on winarm)."""
    matrices = _job_matrix_python_versions()
    assert matrices, (
        "found no `python-version` matrices in the workflow — parser or workflow changed"
    )
    for job, versions in matrices.items():
        expected = _version_strings(drop_cp311="winarm" in job)
        assert sorted(versions) == sorted(expected), (
            f"job {job!r} tests Python {sorted(versions)} but the wheel build ships "
            f"{sorted(expected)}; a built wheel with no matching test/verify cell publishes untested "
            "(the release composition gate does not backstop a missing test entry)."
        )


def test_musl_build_lists_cover_every_built_version():
    """Each ``build-musl-wheels`` ``build:`` list must name one musllinux wheel per built version."""
    includes = _workflow()["jobs"]["build-musl-wheels"]["strategy"]["matrix"]["include"]
    assert includes, "build-musl-wheels has no matrix include entries"
    for entry in includes:
        versions = sorted(
            (int(a), int(b))
            for a, b in re.findall(r"cp(\d)(\d+)-musllinux", entry["build"])
        )
        assert versions == _built_versions(), (
            f"build-musl-wheels arch {entry.get('arch')!r} builds musllinux wheels for {versions} but "
            f"the matrix ships {_built_versions()}; a missing musl build fails the composition gate, "
            "but keep it in step with [tool.cibuildwheel].build regardless."
        )


_COMPANION_STEPS = (
    "Install a real companion plugin",
    "Verify the companion plugin is reachable",
)

# pyramids-lazy depends on h5py, which ships cp310-cp314 wheels and no cp315 (h5py 3.16.0). The
# companion steps install with `--only-binary=:all:`, so on 3.15 pip has nothing to install and no
# permission to build from source, and the step fails. Drop this exclusion -- here and in the
# workflow -- once h5py publishes cp315 wheels.
_COMPANION_UNSUPPORTED_MINORS = ("3.15",)


def _expected_companion_condition() -> str:
    """Return the exact ``if:`` both companion steps must carry, built from the exclusion list."""
    excluded = "".join(
        f" && matrix.python-version != '{minor}'"
        for minor in _COMPANION_UNSUPPORTED_MINORS
    )
    return f"runner.os == 'Windows'{excluded}"


def _companion_steps() -> dict[str, dict]:
    """Map each companion-plugin step in ``test-wheels`` to its parsed step mapping."""
    steps = _workflow()["jobs"]["test-wheels"]["steps"]
    found = {
        step["name"]: step for step in steps if step.get("name") in _COMPANION_STEPS
    }
    assert set(found) == set(_COMPANION_STEPS), (
        f"expected the companion-plugin steps {_COMPANION_STEPS} in test-wheels, found "
        f"{sorted(found)}; the probe that verifies #1841 on a real wheel has been renamed or removed"
    )
    return found


def test_companion_steps_carry_exactly_the_expected_condition():
    """Both companion steps must spell one exact ``if:`` -- compared whole, not by substring.

    Asserting the composed expression rather than its tokens is deliberate. A substring check for
    `runner.os == 'Windows'` and `!= '3.15'` passes an `&&` -> `||` edit, which inverts the gate:
    the probe would run on Linux and macOS at 3.11-3.14 and be skipped on Windows 3.15, while the
    guard reported green. Comparing the whole string also covers the rest of the contract in one
    assertion -- the steps cannot diverge from each other (the verify half exits 1 when the install
    half did not run), cannot lose the Windows gate, and cannot lose an exclusion.

    The cost is that an equivalent respelling (`!(matrix.python-version == '3.15')`) fails too. That
    is intended: one spelling, kept in step with `_COMPANION_UNSUPPORTED_MINORS`, is what makes the
    comparison meaningful.
    """
    expected = _expected_companion_condition()
    for name, step in _companion_steps().items():
        assert step.get("if") == expected, (
            f"companion step {name!r} has `if: {step.get('if')!r}` but must be exactly "
            f"{expected!r}. pyramids-lazy needs h5py, which publishes no cp315 wheel, and the step "
            "installs with --only-binary=:all:. If h5py now ships it, remove the version from "
            "_COMPANION_UNSUPPORTED_MINORS and from the workflow together"
        )


def test_the_excluded_versions_are_actually_in_the_matrix():
    """A stale exclusion is dead weight -- every excluded version must still be built and tested.

    Guards the other direction of a version bump: if 3.15 were dropped from the wheel matrix, the
    condition above would still match and assert nothing useful, and this fails instead.
    """
    tested = _job_matrix_python_versions()["test-wheels"]
    for minor in _COMPANION_UNSUPPORTED_MINORS:
        assert minor in tested, (
            f"_COMPANION_UNSUPPORTED_MINORS excludes Python {minor}, but test-wheels no longer "
            f"tests it (matrix: {tested}); drop the stale exclusion"
        )


_CORE_SELECTOR = '-m "core and not vfs and not slow and not live"'


def _core_suite_steps() -> dict[str, str]:
    """Map each job that runs the bundled wheel's `core` suite to that step's normalised `run` text.

    Whitespace is collapsed so a folded (`>-`), literal (`|`) and plain scalar all compare alike --
    the seven jobs use all three spellings, and the continuation backslashes a literal block keeps
    are irrelevant to what is being asserted.
    """
    found = {}
    for name, job in _workflow()["jobs"].items():
        for step in job.get("steps", []):
            run = " ".join(str(step.get("run", "")).split())
            if "pytest" in run and '-m "core' in run:
                found[name] = run
    return found


def test_every_bundled_core_suite_runs_in_parallel():
    """Every job running the wheel's `core` suite must do so under `pytest-xdist`, and install it.

    #1154 showed the serial suite outgrowing a step budget and being cut off at ~93%; #1153
    parallelised the three jobs that hit the wall, and #1155 the four Linux verify jobs that were
    trending the same way. The invariant is written over *every* job rather than the seven known
    ones so a verify job added later cannot reintroduce the serial form unnoticed.

    `--dist loadfile` (not plain `-n auto`) is required: the suite's fixtures are module-scoped in
    places, so file-level distribution is what keeps the workers independent.
    """
    steps = _core_suite_steps()
    assert len(steps) >= 7, (
        f"expected at least 7 jobs running the bundled `core` suite, found {sorted(steps)}; "
        "if a job was renamed or removed, update this guard deliberately"
    )
    for job, run in steps.items():
        assert "-n auto --dist loadfile" in run, (
            f"job {job!r} runs the `core` suite serially: {run!r}. It must pass "
            "`-n auto --dist loadfile` -- the serial suite has already overrun a step budget once "
            "(#1154) and these jobs gate the release."
        )
        job_text = " ".join(
            str(step.get("run", ""))
            for step in _workflow()["jobs"][job].get("steps", [])
        )
        assert "pytest-xdist" in job_text, (
            f"job {job!r} passes `-n auto` but never installs pytest-xdist, so the step would fail "
            "on an unrecognised argument"
        )


def test_every_bundled_core_suite_keeps_the_live_network_exclusion():
    """The `core` selector must stay spelled exactly, including `and not live`.

    #1791 added `and not live` to close a live-network gap across every release gate. The term is
    easy to drop when copying the invocation between jobs -- the issue that asked for #1155 quoted
    the pre-#1791 selector -- and dropping it makes these hermetic jobs reach the network, where
    they flake on runner connection resets rather than failing on the wheel.
    """
    for job, run in _core_suite_steps().items():
        assert _CORE_SELECTOR in run, (
            f"job {job!r} does not carry the exact selector {_CORE_SELECTOR!r}: {run!r}. "
            "These jobs install a built wheel and must stay hermetic (#1791)."
        )
