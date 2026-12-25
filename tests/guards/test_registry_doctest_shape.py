"""No registry-discovery doctest asserts a bare `{}` as the result of a `*_drivers()` call (#2020).

PR #1983 fixed the raster / vector / sampling / mesh discovery doctests that showed `{}` as the
expected result of a bare `*_drivers()` call. That expectation is a time bomb: it passes only while
no plugin is installed and fails the instant one registers -- including on any CI job that bundles
a plugin. The safe shapes PR #1983 established assert `isinstance(..., dict)` and inspect the names,
never a bare `{}`. This guard pins that fix so it cannot regress anywhere in the source tree.

It flags only the dangerous shape -- a doctest line whose whole expression is a bare registry call
(optionally module-qualified), echoing the registry dict, immediately followed by a `{}` expected
line. An assignment (`drivers = raster_drivers()`) or a wrapped call (`sorted(raster_drivers())`)
echoes nothing or a list, so neither is flagged.
"""

from __future__ import annotations

import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "pyramids"
_BARE_REGISTRY_CALL = re.compile(
    r"^[\w.]*(?:raster_drivers|vector_drivers|sampling_drivers|mesh_drivers|plot_backends)\(\)$"
)


def _bare_empty_dict_offenders(lines: list[str]) -> list[int]:
    """Return the 1-based line numbers of bare-registry-call doctests expecting `{}`.

    Args:
        lines: The source lines of a module (no trailing newlines needed).

    Returns:
        The 1-based indices of each `>>>` line that is a bare registry call followed by a `{}`
        expected-output line; empty when the module has none.
    """
    offenders: list[int] = []
    for index in range(len(lines) - 1):
        stripped = lines[index].strip()
        if stripped.startswith(">>>"):
            expression = stripped[3:].strip()
            if (
                _BARE_REGISTRY_CALL.match(expression)
                and lines[index + 1].strip() == "{}"
            ):
                offenders.append(index + 1)
    return offenders


class TestRegistryDoctestShape:
    """The detector flags the dangerous shape, and no source module exhibits it."""

    def test_detector_flags_a_bare_empty_dict_registry_doctest(self):
        bad = [">>>     raster_drivers()", "            {}", ""]
        assert _bare_empty_dict_offenders(bad) == [1]

    def test_detector_ignores_assignments_and_wrapped_calls(self):
        safe = [
            ">>> drivers = raster_drivers()",
            "{}",
            ">>> sorted(vector_drivers())",
            "[]",
        ]
        assert _bare_empty_dict_offenders(safe) == []

    def test_no_source_module_expects_a_bare_empty_dict_registry(self):
        offenders: list[str] = []
        for path in _SRC.rglob("*.py"):
            for line_number in _bare_empty_dict_offenders(
                path.read_text(encoding="utf-8").splitlines()
            ):
                offenders.append(f"{path.relative_to(_SRC)}:{line_number}")
        assert not offenders, "registry doctests asserting a bare {}: " + ", ".join(
            offenders
        )
