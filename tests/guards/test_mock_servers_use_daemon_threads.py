"""Guard meta-test: every localhost mock server sets ``daemon_threads``.

`socketserver.ThreadingTCPServer` defaults to ``daemon_threads = False`` with
``block_on_close = True``, so ``server_close()`` *joins* any in-flight request thread. A test
whose request is still being served when teardown runs then blocks instead of returning -- the
usual shape of a localhost test that hangs on CI rather than failing. The stdlib sets
``daemon_threads = True`` on its own ``http.server.ThreadingHTTPServer`` for exactly this reason,
which is why the subclass needs no annotation and the bare `ThreadingTCPServer` does.

The suite builds nine servers: eight bare `ThreadingTCPServer` constructions hand-rolled per
module, plus one stdlib `ThreadingHTTPServer`. Of the eight, two set the flag and six did not,
which is the divergence this pins rather than the teardown shapes themselves (those were
measured and all nine release their port and thread, including when the test body raises).

Dependency-free (``pathlib`` only), so it runs in the bare-wheel ``-m core`` job.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_TESTS = _REPO / "tests"

# A bare ThreadingTCPServer construction; `http.server.ThreadingHTTPServer` is excluded on
# purpose, because the stdlib already sets daemon_threads = True on that class.
_CONSTRUCTION = re.compile(r"=\s*(?:socketserver\.)?ThreadingTCPServer\(")


def _modules_constructing_a_threading_tcp_server() -> dict[str, str]:
    """Map each tests/ module that constructs a ``ThreadingTCPServer`` to its text."""
    return {
        str(path.relative_to(_REPO)).replace("\\", "/"): text
        for path in _TESTS.rglob("*.py")
        if "__pycache__" not in path.parts
        and _CONSTRUCTION.search(text := path.read_text(encoding="utf-8"))
    }


def test_every_threading_tcp_server_sets_daemon_threads():
    """A module constructing a ``ThreadingTCPServer`` must also set ``daemon_threads = True``.

    Asserted per module rather than per construction site, because three of them build several
    servers in one module and the attribute is set on each local handle -- a per-site pairing
    would have to parse which handle belongs to which construction, for no extra safety.
    """
    modules = _modules_constructing_a_threading_tcp_server()
    assert len(modules) >= 4, (
        f"expected at least 4 tests/ modules constructing a ThreadingTCPServer, found "
        f"{sorted(modules)}; if the mock servers moved, update this guard deliberately"
    )
    missing = sorted(
        path for path, text in modules.items() if "daemon_threads = True" not in text
    )
    assert not missing, (
        f"these modules construct a ThreadingTCPServer without setting "
        f"`daemon_threads = True`: {missing}. Without it, block_on_close=True makes "
        f"server_close() join in-flight request threads, so teardown hangs instead of "
        f"returning -- set it on the server right after constructing it."
    )


def test_the_count_of_hand_rolled_servers_has_not_grown_silently():
    """A ninth hand-rolled localhost server should be a decision, not an accident.

    `tests/http_mock.py:make_fixed_body_server` is the shared fixed-body server. It cannot serve
    the routed, paged, status-code and header-capturing mocks the other modules need, so those are
    legitimately their own -- but each new one repeats the teardown contract above, so the count is
    pinned to make growth visible.
    """
    sites = sum(
        len(_CONSTRUCTION.findall(text))
        for text in _modules_constructing_a_threading_tcp_server().values()
    )
    assert sites <= 8, (
        f"there are now {sites} hand-rolled ThreadingTCPServer constructions under tests/, up "
        f"from the 8 measured when this landed. Check whether tests/http_mock.py's "
        f"make_fixed_body_server can serve the new case; if it genuinely cannot, raise this "
        f"bound with the reason."
    )
