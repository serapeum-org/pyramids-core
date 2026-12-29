"""Keep the `.aux.xml` files that a test run makes GDAL write out of `tests/data` (#2118).

GDAL may not change a raster that is open for reading. What it computes for one, such as the statistics
of a band, it saves in `<raster>.aux.xml` next to it. Tests in many modules do that to a fixture.

A sidecar can also be part of a fixture: a colour table or an attribute table may be stored in it and
nowhere else. Such a file has to be committed, so git must not ignore it, and then the generated ones
must not stay behind either.

The plugin notes which sidecars exist before the first test, and at the end removes only those that were
not there. `tests/guards/test_fixture_sidecars.py` compares the ones that were there with git.
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent / "data"


def sidecars(folder: Path = DATA) -> frozenset[Path]:
    """Return every GDAL sidecar below `folder`.

    Args:
        folder: The directory to search.

    Returns:
        The paths of the `.aux.xml` files.
    """
    return frozenset(folder.rglob("*.aux.xml"))


class SidecarSweep:
    """Pytest plugin that removes the sidecars its own session added.

    Args:
        folder: The directory to look after.

    Attributes:
        at_start: The sidecars that existed when the session was configured.
    """

    def __init__(self, folder: Path = DATA):
        self.folder = folder
        self.at_start = sidecars(folder)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Sweep once, after every test has run.

        Under `pytest-xdist` the workers leave it to the controller. That one took its list before any
        worker ran a test, and finishes after they have stopped.

        Args:
            session: The session that ends.
        """
        if not hasattr(session.config, "workerinput"):
            self.sweep()

    def sweep(self) -> None:
        """Remove the sidecars that were not there at the start, and warn about one that is in use."""
        # GDAL writes a sidecar when it closes the raster, so close what is only waiting to be collected.
        gc.collect()
        for path in sorted(sidecars(self.folder) - self.at_start):
            try:
                path.unlink(missing_ok=True)
            except PermissionError as error:
                warnings.warn(
                    f"could not remove the generated sidecar {path}: {error}. Delete it by hand.",
                    stacklevel=2,
                )
