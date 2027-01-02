"""The tests and the example notebooks use nothing of the computer that runs them.

- Not the cloud keys of the developer. GDAL reads them from the environment and from `~/.aws`. They would sign
  the requests of the tests, and a comparison that fails would print the ones in the environment.
- Not the datum grids of PROJ, which it downloads while a test runs. The answer then depends on the network.
- Not a network port that another pytest worker gave to its notebook kernel.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pyproj.network
import pytest
from osgeo import osr

from tests import _notebook_ports
from tests._notebook_ports import PORTS_PER_WORKER, WorkerPorts

pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FAKE = {
    "AWS_ACCESS_KEY_ID": "not-a-key",
    "AWS_SECRET_ACCESS_KEY": "not-a-secret",
    "AZURE_STORAGE_ACCESS_KEY": "not-a-key",
    "GS_SECRET_ACCESS_KEY": "not-a-secret",
    "GOOGLE_APPLICATION_CREDENTIALS": "not-a-file.json",
}
_LEFT_OVER = f"""
import os
import tests.conftest
from osgeo import gdal
gdal.UseExceptions()
left = [name for name in {sorted(_FAKE)!r} if name in os.environ or gdal.GetConfigOption(name)]
try:
    signed = gdal.GetSignedURL("/vsis3/a-bucket/a-key", ["REGION=eu-west-1"])
except RuntimeError:
    signed = None
print(left, bool(signed))
"""


def test_the_root_conftest_removes_the_cloud_keys(tmp_path):
    """No key is left, neither from a variable nor from the profile in `~/.aws`.

    Test scenario:
        A process gets fake keys both ways and imports the root conftest. GDAL then has nothing to sign with.
    """
    profile = tmp_path / ".aws" / "credentials"
    profile.parent.mkdir()
    profile.write_text(
        "[default]\naws_access_key_id = not-a-key\naws_secret_access_key = not-a-secret\n",
        encoding="utf-8",
    )
    home = {"HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    done = subprocess.run(
        [sys.executable, "-c", _LEFT_OVER],
        cwd=_REPO_ROOT,
        env={**os.environ, **_FAKE, **home, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[] False"


def test_proj_downloads_nothing():
    """Neither `pyproj` nor GDAL may fetch a grid. The conda environments switch that on."""
    assert not pyproj.network.is_network_enabled()
    assert not osr.GetPROJEnableNetwork()


def test_two_workers_never_take_one_port():
    """The ports of a worker are its own, and it goes through all of them before one comes back."""
    first, second = WorkerPorts("gw0"), WorkerPorts("gw1")
    ports = [
        [each.next_free("127.0.0.1") for _ in range(50)] for each in (first, second)
    ]
    assert not set(ports[0]) & set(ports[1])
    assert all(len(set(taken)) == 50 for taken in ports)
    assert max(ports[0]) < min(ports[1]) < min(ports[0]) + 2 * PORTS_PER_WORKER


def test_a_port_that_is_in_use_is_passed_over(monkeypatch):
    """A busy port is skipped, and a range without a free port says so.

    Test scenario:
        The range is cut to two ports. One of them is held open, and then both.
    """
    monkeypatch.setattr(_notebook_ports, "PORTS_PER_WORKER", 2)
    ports = WorkerPorts("gw9000")
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", ports.next_free("127.0.0.1")))
        free = ports.next_free("127.0.0.1")
        assert [ports.next_free("127.0.0.1") for _ in range(2)] == [free, free]
        second.bind(("127.0.0.1", free))
        with pytest.raises(RuntimeError, match="none of the 2 ports"):
            ports.next_free("127.0.0.1")
