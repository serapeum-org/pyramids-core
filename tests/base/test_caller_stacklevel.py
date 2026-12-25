"""Behaviour contract for the consolidated ``_caller_stacklevel`` (#1961).

A ``warnings.warn`` stacklevel must blame the first frame *outside* pyramids, whichever façade/engine
route reached the warning. Six copies had drifted: four compared a raw ``co_filename`` and so
mis-blamed on a lowercased Windows drive letter (``c:\\...`` vs the resolved ``C:\\...``) and on a
sibling distribution whose name merely starts with ``pyramids`` (``pyramids_lazy``). This pins the
contract against the canonical home and against every call-site module, so a copy that reverts to a
raw comparison fails here.

The frames are synthesised with :func:`compile` so each carries a chosen ``co_filename`` -- the real
variable the bug turns on -- without needing an actual plugin on disk.
"""

from __future__ import annotations

import importlib
from functools import partial
from pathlib import Path

import pytest

import pyramids.base._stacklevel as _stacklevel

_PKG_DIR = Path(_stacklevel.__file__).resolve().parents[1]  # .../src/pyramids
_USER_FILE = str(_PKG_DIR.parent.parent / "user_script.py")  # outside the package
_PYRAMIDS_FILE = str(_PKG_DIR / "engines" / "_synthetic.py")  # inside the package
_PYRAMIDS_FILE_LOWER_DRIVE = (
    _PYRAMIDS_FILE[0].lower() + _PYRAMIDS_FILE[1:]
    if _PYRAMIDS_FILE[1:2] == ":"
    else _PYRAMIDS_FILE
)
_SIBLING_FILE = str(
    _PKG_DIR.parent / "pyramids_lazy" / "backend.py"
)  # sibling, not pyramids

# Each synthetic function is ``_f(nxt): return nxt()`` compiled under a chosen filename; chaining
# them with functools.partial adds no intervening Python frame, so the stack is exactly the files
# named, ending at this test module (which is outside the package).
_FRAME_BODY = "def _f(nxt):\n    return nxt()\n"


def _frame(co_filename: str):
    namespace: dict = {}
    exec(compile(_FRAME_BODY, co_filename, "exec"), namespace)  # noqa: S102 - controlled source
    return namespace["_f"]


def _call_through(files: list[str], target) -> int:
    """Invoke ``target`` under a stack whose frames carry ``files`` top-to-bottom."""
    call = target
    for co_filename in reversed(files):
        call = partial(_frame(co_filename), call)
    return call()


_CALL_SITES = [
    ("pyramids.base._stacklevel", "_caller_stacklevel"),
    ("pyramids.dataset.engines.io", "_caller_stacklevel"),
    ("pyramids.dataset.engines.analysis", "_caller_stacklevel"),
    ("pyramids.dataset.ops.io", "_caller_stacklevel"),
    ("pyramids.netcdf.engines.interop", "_caller_stacklevel"),
    ("pyramids.netcdf.ugrid.partitions", "_caller_stacklevel"),
    ("pyramids.netcdf.engines._along_dim", "_user_stacklevel"),
]


def _resolve(module_name: str, attr: str):
    return getattr(importlib.import_module(module_name), attr)


@pytest.mark.parametrize("module_name, attr", _CALL_SITES)
class TestCallerStacklevel:
    """Every call site resolves the same correct stacklevel, whatever route reached the warning."""

    def test_direct_user_call_is_one(self, module_name, attr):
        """A user frame calling the helper directly is blamed at its own line (stacklevel 1)."""
        fn = _resolve(module_name, attr)
        assert _call_through([_USER_FILE], fn) == 1

    def test_lowercased_drive_pyramids_frame_is_skipped(self, module_name, attr):
        """A pyramids frame spelled with a lowercased drive letter is still skipped (the live bug)."""
        fn = _resolve(module_name, attr)
        assert _call_through([_USER_FILE, _PYRAMIDS_FILE_LOWER_DRIVE], fn) == 2

    def test_sibling_distribution_frame_is_not_pyramids(self, module_name, attr):
        """A ``pyramids_lazy`` frame is treated as the user's (blamed at its own line), not skipped."""
        fn = _resolve(module_name, attr)
        assert _call_through([_SIBLING_FILE], fn) == 1

    def test_nested_pyramids_frames_all_skipped(self, module_name, attr):
        """Two stacked pyramids frames above the user frame give stacklevel 3."""
        fn = _resolve(module_name, attr)
        assert _call_through([_USER_FILE, _PYRAMIDS_FILE, _PYRAMIDS_FILE], fn) == 3


def test_default_returned_when_stack_is_all_pyramids(monkeypatch):
    """When every frame is pyramids' own, the ``default`` arm fires (latent, so unit-tested directly)."""

    class _Code:
        def __init__(self, co_filename: str) -> None:
            self.co_filename = co_filename

    class _Frame:
        def __init__(self, co_filename: str, back) -> None:
            self.f_code = _Code(co_filename)
            self.f_back = back

    inside = _stacklevel._PYRAMIDS_ROOT + "x.py"
    chain = _Frame(inside, _Frame(inside, None))
    monkeypatch.setattr(_stacklevel.sys, "_getframe", lambda depth=0: chain)
    assert _stacklevel._caller_stacklevel(default=9) == 9
