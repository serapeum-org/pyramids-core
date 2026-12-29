"""Guard: a GDAL sidecar that belongs to a fixture is committed with it (#2118).

`.gitignore` ignored every `*.xml`, to keep the sidecars GDAL generates out of git. It could not tell
them from the ones a fixture needs, such as the colour table in `coello-with-color-table.tif.aux.xml`.
A contributor who added such a raster committed the `.tif` alone, and it read differently in CI.

Sidecars below `tests/data` are no longer ignored, and `tests/_sidecars.py` removes the ones a test run
adds. What is left next to a tracked raster was forgotten, or left by a run that was killed, or belongs
to another run that has not finished.

The module asks git, so it has no `core` marker: some wheel jobs run the tests in an image without git.
"""

from __future__ import annotations

import gc
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import pytest

from tests._sidecars import SidecarSweep, sidecars

_REPO = Path(__file__).resolve().parents[2]
_SUFFIX = ".aux.xml"


def _git(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run git in the repository and return what it answered."""
    return subprocess.run(
        ["git", *arguments], cwd=_REPO, capture_output=True, text=True, check=False
    )


def _forgotten(found: Iterable[str], tracked: set[str]) -> list[str]:
    """Return the sidecars git does not track, of the rasters it does."""
    return sorted(
        path
        for path in found
        if path not in tracked and path.removesuffix(_SUFFIX) in tracked
    )


def test_no_tracked_raster_has_an_untracked_sidecar(request):
    """Every sidecar that stood next to a tracked raster when the session began is tracked too.

    Args:
        request: Gives access to the plugin that made the list, before any test could add to it.
    """
    listed = _git("ls-files", "-z", "--", "tests/data")
    assert listed.returncode == 0, f"git ls-files failed: {listed.stderr}"
    at_start = request.config.pluginmanager.get_plugin("fixture-sidecars").at_start
    forgotten = _forgotten(
        (path.relative_to(_REPO).as_posix() for path in at_start),
        set(listed.stdout.split("\0")),
    )
    assert not forgotten, (
        f"git does not track these sidecars, and does track their rasters: {forgotten}. If a "
        f"raster needs its sidecar, commit it with `git add`. If GDAL generated it, delete it: "
        f"without it, the raster reads as it does in CI."
    )


@pytest.mark.parametrize(
    "path, ignored",
    [
        ("tests/data/new.tif.aux.xml", False),
        ("tests/data/geotiff/new.tif.aux.xml", False),
        ("tests/data/geotiff/coello-with-color-table.tif.aux.xml", False),
        ("tests/data/geotiff/raster-with-attribute-table.tif.aux.xml", False),
        ("tests/data/not-used/old.tif.aux.xml", True),
        ("output/result.tif.aux.xml", True),
        ("scratch.xml", True),
    ],
)
def test_only_the_sidecars_of_the_fixtures_are_not_ignored(path, ignored):
    """git shows a new sidecar below `tests/data`, and still ignores XML everywhere else.

    `--no-index` asks for the rule alone. Without it git never calls a tracked file ignored.

    Args:
        path: A path in the repository. It does not have to exist.
        ignored: Whether `.gitignore` has to cover it.
    """
    answer = _git("check-ignore", "--no-index", "--quiet", path)
    assert answer.returncode == (0 if ignored else 1), (
        f"{path} is {'not ' if ignored else ''}ignored by .gitignore. {answer.stderr}"
    )


@pytest.mark.parametrize(
    "found, expected",
    [
        ("tests/data/a.tif.aux.xml", ["tests/data/a.tif.aux.xml"]),
        ("tests/data/b.tif.aux.xml", []),
        ("tests/data/scratch.tif.aux.xml", []),
    ],
    ids=["forgotten", "tracked", "raster-not-tracked"],
)
def test_a_forgotten_sidecar_is_found(found, expected):
    """The check reports an untracked sidecar only next to a raster that git has.

    Args:
        found: A sidecar on disk.
        expected: What the check has to report.
    """
    tracked = {"tests/data/a.tif", "tests/data/b.tif", "tests/data/b.tif.aux.xml"}
    assert _forgotten([found], tracked) == expected


_RUN = """
from pathlib import Path

from tests._sidecars import SidecarSweep


def pytest_configure(config):
    config.pluginmanager.register(SidecarSweep(Path(__file__).parent), "fixture-sidecars")
"""

_TESTS = """
import atexit
from pathlib import Path

import pytest


@pytest.mark.parametrize("number", range(4))
def test_writes_a_sidecar(number):
    Path(__file__).with_name(f"{number}.tif.aux.xml").touch()
    atexit.register(Path(__file__).with_name(f"{number}-at-exit.tif.aux.xml").touch)
"""


class _LateRaster:
    """A raster in a reference cycle. It writes its sidecar when the garbage collector closes it."""

    def __init__(self, sidecar: Path):
        self.sidecar = sidecar
        self.itself = self

    def __del__(self):
        self.sidecar.touch()


class _Session:
    """The part of a pytest session that the sweep reads."""

    def __init__(self, **config):
        self.config = type("Config", (), config)()


class TestTheSweep:
    """`tests/_sidecars.py` removes what the session added, and nothing else."""

    def test_only_the_new_sidecars_are_removed(self, tmp_path):
        """A sidecar that was there before the tests stays, and so does the raster.

        Args:
            tmp_path: Stands in for `tests/data`.
        """
        (tmp_path / "sub").mkdir()
        kept = tmp_path / "sub" / "old.tif.aux.xml"
        kept.touch()
        sweep = SidecarSweep(tmp_path)
        raster = tmp_path / "sub" / "new.tif"
        raster.touch()
        (tmp_path / "sub" / "new.tif.aux.xml").touch()
        sweep.pytest_sessionfinish(_Session())
        assert sidecars(tmp_path) == {kept}
        assert raster.exists()

    def test_a_raster_that_waits_for_the_collector_is_closed_first(self, tmp_path):
        """GDAL writes the sidecar when a raster is closed, which may be later than its last use.

        Args:
            tmp_path: Stands in for `tests/data`.
        """
        sweep = SidecarSweep(tmp_path)
        _LateRaster(tmp_path / "late.tif.aux.xml")
        sweep.sweep()
        gc.collect()
        assert not sidecars(tmp_path)

    def test_nothing_is_left_after_a_run_with_workers(self, tmp_path):
        """The controller sweeps after its workers have stopped, as in the CI step that uses them.

        GDAL closes a raster that is still open when the process ends, so a worker writes some sidecars
        after its last test.

        Args:
            tmp_path: Holds a small suite whose tests write sidecars, and one from before the run.
        """
        (tmp_path / "conftest.py").write_text(_RUN, encoding="utf-8")
        (tmp_path / "test_writes.py").write_text(_TESTS, encoding="utf-8")
        (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
        kept = tmp_path / "old.tif.aux.xml"
        kept.touch()
        options = ["--disable-plugin-autoload", "-p", "xdist.plugin", "-n", "2", "-q"]
        run = subprocess.run(
            [sys.executable, "-m", "pytest", *options, str(tmp_path)],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        assert "4 passed" in run.stdout, run.stdout + run.stderr
        assert sidecars(tmp_path) == {kept}

    def test_a_worker_leaves_the_sweep_to_the_controller(self, tmp_path):
        """A sibling worker may still be reading the raster.

        Args:
            tmp_path: Stands in for `tests/data`.
        """
        sweep = SidecarSweep(tmp_path)
        added = tmp_path / "new.tif.aux.xml"
        added.touch()
        sweep.pytest_sessionfinish(_Session(workerinput={"workerid": "gw0"}))
        assert sidecars(tmp_path) == {added}

    def test_a_sidecar_that_is_in_use_is_reported(self, tmp_path, monkeypatch):
        """Windows refuses to delete an open file. The run does not fail, and says what is left.

        Args:
            tmp_path: Stands in for `tests/data`.
            monkeypatch: Makes the deletion fail.
        """

        def refuse(self, missing_ok=False):
            raise PermissionError(32, "The process cannot access the file")

        sweep = SidecarSweep(tmp_path)
        (tmp_path / "new.tif.aux.xml").touch()
        monkeypatch.setattr(Path, "unlink", refuse)
        with pytest.warns(UserWarning, match="could not remove the generated sidecar"):
            sweep.sweep()
