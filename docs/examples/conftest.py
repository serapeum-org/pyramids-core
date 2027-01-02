"""How pytest runs the example notebooks: on several workers, and without what this computer holds.

`tests/conftest.py` does not apply to this folder.
"""

import sys
from pathlib import Path

from jupyter_client.connect import LocalPortCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests._environment import isolate_from_the_computer
from tests._notebook_ports import WorkerPorts

# The kernels inherit the environment of the worker that starts them.
isolate_from_the_computer()


class WorkerPortCache(LocalPortCache):
    """The ports of `jupyter_client`, from the range of this pytest worker."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._worker_ports = WorkerPorts.of_this_process()

    def find_available_port(self, ip: str) -> int:
        """A free port that neither this worker nor another one hands to a second kernel."""
        port = self._worker_ports.next_free(ip)
        while port in self.currently_used_ports:
            port = self._worker_ports.next_free(ip)
        self.currently_used_ports.add(port)
        return port


# The first one that is made becomes the instance of the base class as well, which is what a kernel asks.
WorkerPortCache.instance()
