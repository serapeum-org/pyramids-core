"""Ports for the notebook kernels of one pytest worker."""

from __future__ import annotations

import itertools
import os
import socket

FIRST_PORT = 20_000
PORTS_PER_WORKER = 600


class WorkerPorts:
    """Free ports from a range that no other pytest worker uses.

    `jupyter_client` asks the system for a free port, closes it, and hands the number to the kernel, which opens it
    later. It gives no port away twice, but only within one process, and each worker of `pytest-xdist` is a process
    of its own. The ranges lie below the ports that Linux and Windows hand out by themselves.

    Args:
        worker: The name that `pytest-xdist` gives the worker, `gw0`, `gw1` and so on.
    """

    def __init__(self, worker: str):
        first = FIRST_PORT + int(worker.removeprefix("gw")) * PORTS_PER_WORKER
        self._ports = itertools.cycle(range(first, first + PORTS_PER_WORKER))

    @classmethod
    def of_this_process(cls) -> WorkerPorts:
        """The ports of the worker that runs this, or of the first one without `pytest-xdist`."""
        return cls(os.environ.get("PYTEST_XDIST_WORKER", "gw0"))

    def next_free(self, ip: str) -> int:
        """The next port of the range that can be opened.

        Args:
            ip: The address the kernel listens on.

        Returns:
            int: The port. The same one comes back only after the whole range.

        Raises:
            RuntimeError: Every port of the range is in use.
        """
        for port in itertools.islice(self._ports, PORTS_PER_WORKER):
            with socket.socket() as probe:
                try:
                    probe.bind((ip, port))
                except OSError:
                    continue
            return port
        raise RuntimeError(
            f"none of the {PORTS_PER_WORKER} ports of this worker is free"
        )
