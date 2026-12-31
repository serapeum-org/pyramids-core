"""The root `conftest.py` keeps two things of the computer out of the tests.

- The cloud credentials of the person who runs them. GDAL reads them from the environment. They would sign
  the requests of the tests, and a comparison that fails would print them.
- The datum grids of PROJ, which it downloads while a test runs. The answer then depends on the network.
"""

import os
import subprocess
import sys
from pathlib import Path

import pyproj.network
import pytest
from osgeo import osr

pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAKE = {
    "AWS_ACCESS_KEY_ID": "not-a-key",
    "AWS_SECRET_ACCESS_KEY": "not-a-secret",
    "AZURE_STORAGE_ACCESS_KEY": "not-a-key",
    "GS_SECRET_ACCESS_KEY": "not-a-secret",
    "GOOGLE_APPLICATION_CREDENTIALS": "not-a-file.json",
}


def test_the_root_conftest_removes_them():
    """Importing the root conftest leaves none of them, for GDAL or for a process that a test starts."""
    code = (
        "import os, tests.conftest\n"
        "from osgeo import gdal\n"
        f"print([name for name in {sorted(_FAKE)!r} if name in os.environ or gdal.GetConfigOption(name)])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPO_ROOT,
        env={**os.environ, **_FAKE, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[]"


def test_proj_downloads_nothing():
    """Neither `pyproj` nor GDAL may fetch a grid. The conda environments switch that on."""
    assert not pyproj.network.is_network_enabled()
    assert not osr.GetPROJEnableNetwork()
