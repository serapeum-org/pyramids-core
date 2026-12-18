"""Verify a real companion GDAL plugin is reachable from an installed Windows wheel (#1841).

Run on `windows-2022` in `bundle-pypi-wheels.yml`'s `test-wheels` job, after the bare-core
suite, with `pyramids-lazy[parquet]` installed on top of the built `pyramids-core` wheel.

Why here and nowhere else: a companion plugin links against the wheel's *vendored*
`gdal-<hash>.dll`, which only exists in an installed platform wheel. Every pixi/conda
environment ships a plain `gdal.dll` instead, so no `tests.yml` leg can exercise this path --
which is why #1841 reproduced only on published wheels and never locally.

What it asserts, and what it only reports:

* **Asserted** -- core's own contract, deterministic: the companion directory is discovered by
  the entry-point scan, is on `GDAL_DRIVER_PATH`, and is on `%PATH%`. The last is the #1841
  fix; without it the plugin's sibling Arrow DLLs cannot be resolved by the plain `LoadLibrary`
  GDAL uses, and the load fails with error 126 naming the plugin.
* **Reported, not asserted** -- whether the plugin then actually loads. That depends on how the
  companion was built (its import library must name the same hashed GDAL the wheel ships, see
  serapeum-org/pyramids-lazy#106), which is the companion's concern, not core's. Failing core's
  release pipeline on a third-party build defect would put the wrong repo on the hook, so the
  outcome is printed loudly and the exit status is left to the assertions above.

Exits non-zero on a failed assertion; prints a diagnosis and exits zero otherwise.
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

FAILURES: list[str] = []


def _check(condition: bool, label: str, detail: str) -> bool:
    """Record a pass/fail line and return the condition."""
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if detail:
        print(f"         {detail}")
    if not condition:
        FAILURES.append(label)
    return condition


def main() -> int:
    """Assert the companion contract, then probe a real plugin load."""
    if sys.platform != "win32":
        print("not Windows -- nothing to verify here")
        return 0

    import pyramids  # noqa: F401  -- the import under test; it is what registers the dirs
    from pyramids.base._gdal_plugins import companion_plugin_dirs

    print("Companion plugin directories")
    dirs = companion_plugin_dirs()
    for path in dirs:
        print(f"    {path}")
    if not _check(bool(dirs), "a companion plugin directory is registered", ""):
        print(
            "\npyramids-lazy is not installed, or ships no gdalplugins/ -- cannot verify"
        )
        return 1

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    driver_path = os.environ.get("GDAL_DRIVER_PATH", "").split(os.pathsep)

    print("\nCore's contract (#1841)")
    for companion in dirs:
        entry = str(companion)
        _check(
            entry in path_entries,
            f"{companion.name} is on %PATH%",
            "" if entry in path_entries else f"missing: {entry}",
        )
        _check(
            entry in driver_path,
            f"{companion.name} is on GDAL_DRIVER_PATH",
            "" if entry in driver_path else f"missing: {entry}",
        )
        dlls = sorted(p.name for p in companion.glob("*.dll"))
        print(f"         DLLs shipped there: {len(dlls)}")
        for name in dlls[:12]:
            print(f"           {name}")

    print("\nReal plugin load (reported, not asserted -- see pyramids-lazy#106)")
    _probe_parquet_driver()

    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)} assertion(s): {'; '.join(FAILURES)}")
        return 1
    print("\nOK: every companion directory is on both %PATH% and GDAL_DRIVER_PATH")
    return 0


def _probe_parquet_driver() -> None:
    """Force a full load of the Parquet driver and report what happened.

    Registration alone proves nothing: GDAL registers a deferred plugin from its metadata
    without resolving the dependent DLLs, so the driver is handed back and the `LoadLibrary`
    only happens at first real use. Creating a dataset is what forces it.
    """
    from osgeo import gdal, ogr

    gdal.UseExceptions()
    driver = ogr.GetDriverByName("Parquet")
    if driver is None:
        print("  [SKIP] the Parquet driver did not register at all")
        return
    print(
        "  [INFO] the Parquet driver is registered (deferred registration proves no load)"
    )
    with tempfile.TemporaryDirectory() as tmp:
        target = str(Path(tmp) / "probe.parquet")
        try:
            source = driver.CreateDataSource(target)
        except Exception:
            print(
                "  [INFO] a real load FAILED -- this is the #1841 / pyramids-lazy#106 symptom:"
            )
            traceback.print_exc()
            print(
                "  [INFO] core put the directory on %PATH% (asserted above); the remaining"
            )
            print(
                "         failure is the companion's own GDAL link, not core's search path"
            )
        else:
            if source is None:
                print("  [INFO] CreateDataSource returned None without raising")
            else:
                source = None
                print(
                    "  [GOOD] the plugin loaded and created a dataset -- the end-to-end path works"
                )


if __name__ == "__main__":
    sys.exit(main())
