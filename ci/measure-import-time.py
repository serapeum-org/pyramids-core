"""Measure how long `import pyramids` and its GDAL prerequisites take, and say where the time goes.

Run with no arguments to get the full report; the script re-executes itself once per phase in a fresh
subprocess, because an import is cached after the first one in a process and would otherwise measure
as free.

Both a wall clock and a CPU clock are reported for every phase. The distinction is the point: a phase
that burns wall time without CPU is *waiting* -- on a filesystem filter driver, a network mount on
`PATH`, or a loader lock -- while one that burns both is genuinely computing. A local Windows report
showed `import osgeo` at 577s wall against 0.08s CPU, which is what prompted this script.

Examples:
    - Full report

        ```bash
        python ci/measure-import-time.py
        ```

    - One phase, for use under an external profiler

        ```bash
        python ci/measure-import-time.py --phase osgeo-pkg
        ```
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time

PHASES = ("osgeo-pkg", "osgeo-gdal", "pyramids")

_PHASE_HELP = "Measure a single phase in this process and print one JSON object; omit for the report."


def _time_phase(phase: str) -> dict[str, float | str]:
    """Import `phase`'s target and return its wall and CPU cost.

    Args:
        phase: One of `PHASES`.

    Returns:
        A mapping with the phase name, `wall` seconds, `cpu` seconds, and any import error.
    """
    wall0, cpu0 = time.perf_counter(), time.process_time()
    error = ""
    try:
        if phase == "osgeo-pkg":
            __import__("osgeo")
        elif phase == "osgeo-gdal":
            __import__("osgeo.gdal")
        else:
            __import__("pyramids")
    except Exception as exc:  # noqa: BLE001 - the report must survive a failing import
        error = f"{type(exc).__name__}: {exc}"
    return {
        "phase": phase,
        "wall": time.perf_counter() - wall0,
        "cpu": time.process_time() - cpu0,
        "error": error,
    }


def _gdal_path_probe() -> dict[str, object]:
    """Reproduce the `gdal*.dll` scan that `osgeo/__init__.py` runs over `PATH` on Windows.

    The upstream package globs each `PATH` entry for `gdal*.dll`/`libgdal*.dll` and stops at the
    first hit, so a slow or dead entry *before* that one is paid on every import. This reports the
    cost and the index of the hit so a slow scan is visible rather than inferred.

    Returns:
        A mapping describing the scan: entry count, the hit's index and path, and seconds spent.
    """
    entries = os.environ.get("PATH", "").split(os.pathsep)
    wall0 = time.perf_counter()
    hit_index, hit_path = -1, ""
    for index, entry in enumerate(entries):
        try:
            found = glob.glob(os.path.join(entry, "gdal*.dll")) or glob.glob(
                os.path.join(entry, "libgdal*.dll")
            )
        except OSError:
            found = []
        if found:
            hit_index, hit_path = index, entry
            break
    return {
        "path_entries": len(entries),
        "scanned": hit_index + 1 if hit_index >= 0 else len(entries),
        "hit_index": hit_index,
        "hit_path": hit_path,
        "seconds": time.perf_counter() - wall0,
    }


def _environment() -> dict[str, object]:
    """Collect the environment facts that change an import's cost, for the report header."""
    keys = (
        "GDAL_DRIVER_PATH",
        "GDAL_DATA",
        "PROJ_DATA",
        "PROJ_NETWORK",
        "USE_PATH_FOR_GDAL_PYTHON",
    )
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "env": {key: os.environ.get(key, "") for key in keys},
        "gdal_path_probe": _gdal_path_probe(),
    }


def _run_phase_in_subprocess(phase: str) -> dict[str, float | str]:
    """Run one phase in a fresh interpreter so the import is not already cached.

    Args:
        phase: One of `PHASES`.

    Returns:
        The child's parsed result, or a synthesised record carrying its failure.
    """
    completed = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--phase", phase],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        result = json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        result = {
            "phase": phase,
            "wall": float("nan"),
            "cpu": float("nan"),
            "error": f"child failed rc={completed.returncode}: {completed.stderr.strip()[:300]}",
        }
    return result


def _report(repeats: int) -> int:
    """Print the environment header and a timing row per phase per repeat.

    Args:
        repeats: How many fresh subprocesses to run for each phase.

    Returns:
        A process exit status: non-zero when any phase failed to import.
    """
    environment = _environment()
    print(json.dumps(environment, indent=2, sort_keys=True), flush=True)
    probe = environment["gdal_path_probe"]
    print(
        f"\nPATH scan for gdal*.dll: {probe['seconds']:.2f}s over {probe['scanned']} of "
        f"{probe['path_entries']} entries (hit index {probe['hit_index']})\n",
        flush=True,
    )
    print(f"{'phase':<14}{'run':>5}{'wall (s)':>12}{'cpu (s)':>10}  note", flush=True)
    failures = 0
    for phase in PHASES:
        for run in range(1, repeats + 1):
            result = _run_phase_in_subprocess(phase)
            note = result["error"] or (
                "waiting, not computing" if _is_stalled(result) else ""
            )
            failures += 1 if result["error"] else 0
            print(
                f"{phase:<14}{run:>5}{result['wall']:>12.2f}{result['cpu']:>10.2f}  {note}",
                flush=True,
            )
    return 1 if failures else 0


def _is_stalled(result: dict[str, float | str]) -> bool:
    """Say whether a phase spent real time without spending CPU, the signature of blocking I/O.

    Args:
        result: One `_time_phase` record.

    Returns:
        True when the phase took over 5s of wall clock and under a tenth of that in CPU.
    """
    wall, cpu = float(result["wall"]), float(result["cpu"])
    return wall > 5.0 and cpu < wall / 10.0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and either time one phase or print the whole report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase", choices=PHASES, default=None, help=_PHASE_HELP)
    parser.add_argument(
        "--repeats", type=int, default=2, help="Fresh runs per phase (default 2)."
    )
    args = parser.parse_args(argv)
    if args.phase:
        print(json.dumps(_time_phase(args.phase)), flush=True)
        status = 0
    else:
        status = _report(args.repeats)
    return status


if __name__ == "__main__":
    sys.exit(main())
