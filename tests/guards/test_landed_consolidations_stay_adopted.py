"""Guard meta-test: helpers extracted by an earlier consolidation stay adopted at their call sites.

A consolidation is uniquely easy to lose. Re-inlining a shared helper is **behaviour-preserving**,
so every behavioural test stays green while the duplication quietly comes back.

These assertions are therefore structural, not behavioural: they check that the call sites still
reach the helper, and (where the inline form has a distinctive shape) that the inline form has not
reappeared. Each helper below was extracted by #1602; the counts are the adoption measured when
this guard landed, so a *new* call site is also surfaced rather than silently joining the old ones.

Dependency-free (`pathlib` only), so it runs in the bare-wheel `-m core` job.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "src" / "pyramids"


def _read(relative: str) -> str:
    """Return the text of a path under `src/pyramids`."""
    return (_SRC / relative).read_text(encoding="utf-8")


def _sources() -> dict[str, str]:
    """Map every `src/pyramids` module's repo-relative path to its text."""
    return {
        str(path.relative_to(_REPO)).replace("\\", "/"): path.read_text(
            encoding="utf-8"
        )
        for path in _SRC.rglob("*.py")
    }


def test_build_exclude_list_is_still_imported_by_both_consumers():
    """`dataset/_exclude.py`'s helper must stay imported by `collection` and `engines/analysis`.

    Pinned by the import rather than by the inline shape: the inlined form was three generic lines
    (`[] if no_data is None else [no_data]`, an `append`, a `return`) that no pattern can match
    without firing on unrelated code. The import is the honest signal.
    """
    for module in ("dataset/collection.py", "dataset/engines/analysis.py"):
        assert "from pyramids.dataset._exclude import" in _read(module), (
            f"src/pyramids/{module} no longer imports from dataset/_exclude.py. The no-data "
            f"exclusion list was consolidated there by #1602 after being inlined in several "
            f"copies; re-inlining it is behaviour-preserving, so no other test would notice."
        )

    calls = sum(
        text.count("build_exclude_list(")
        for path, text in _sources().items()
        if not path.endswith("dataset/_exclude.py")
    )
    assert calls >= 4, (
        f"build_exclude_list is called at only {calls} site(s) in src/, down from the 4 that "
        f"adopted it. A call site that stopped using it has very likely re-inlined the list."
    )


def test_the_overview_walk_lives_only_in_the_shared_enumerator():
    """Only `dataset/cog/_overviews.py` may walk a band's overview pyramid.

    `range(... GetOverviewCount())` is the enumeration walk; a bare `GetOverviewCount()` is just a
    count and stays legitimate in several modules (`cog/validate.py`, `engines/cog.py`,
    `engines/io.py`), so the pin is deliberately the `range(...)` form rather than the method name.
    """
    walkers = sorted(
        path
        for path, text in _sources().items()
        if "range(" in text
        and "GetOverviewCount()" in text
        and any(
            "range(" in line and "GetOverviewCount()" in line
            for line in text.splitlines()
        )
    )
    assert walkers == ["src/pyramids/dataset/cog/_overviews.py"], (
        f"the overview-pyramid walk appears outside the shared enumerator: {walkers}. "
        f"`enumerate_overviews` is the single source of that walk (#1602) -- `cog/inspect.py` and "
        f"`cog/validate.py` wrap its tuples into their own shapes instead of walking again."
    )

    for module in ("dataset/cog/inspect.py", "dataset/cog/validate.py"):
        assert (
            "from pyramids.dataset.cog._overviews import enumerate_overviews"
            in _read(module)
        ), f"src/pyramids/{module} no longer imports enumerate_overviews."


def test_the_north_up_predicate_lives_only_on_the_geotransform():
    """The north-up test must stay a `GeoTransform` property, not an inline sign check.

    The inline form compares the pixel-height sign directly. Keeping that comparison inside
    `transform.py` is what makes `is_north_up` meaningful: a caller re-deriving it from raw
    geotransform indices gets the *axis-aligned* check wrong exactly as often as it gets the signs
    right, which is the bug the consolidation removed.
    """
    offenders = sorted(
        path
        for path, text in _sources().items()
        if "pixel_height < 0" in text and not path.endswith("dataset/transform.py")
    )
    assert not offenders, (
        f"these modules re-derive the north-up predicate instead of reading "
        f"GeoTransform.is_north_up: {offenders}. Use the property (#1602)."
    )

    spatial = _read("dataset/engines/spatial.py")
    assert spatial.count(".is_north_up") >= 2, (
        f"engines/spatial.py reads .is_north_up at only {spatial.count('.is_north_up')} site(s), "
        f"down from the 2 that adopted it."
    )


def test_the_analysis_engine_has_no_band_check_of_its_own():
    """`engines/analysis.py` must check a band index through `validate_band_index` only.

    It carried a private `_require_band` beside the shared helper it already imported, with the
    same condition and the same message (#2057).
    """
    analysis = _read("dataset/engines/analysis.py")
    assert "def _require_band" not in analysis, (
        "engines/analysis.py defines _require_band again. Call validate_band_index instead."
    )
    calls = analysis.count("validate_band_index(")
    assert calls >= 10, (
        f"engines/analysis.py calls validate_band_index at only {calls} site(s), and 10 or more "
        f"adopted it. A method that stopped has very likely written the check out again."
    )


def test_a_dotted_operation_path_is_resolved_in_one_place():
    """Only `base/_engine_path.py` may walk a path such as `"spatial.crop"` to its method.

    Three modules did, each in its own way, and none said which part of a wrong path was wrong
    (#2060). The two shapes they used are pinned, with the import that replaced them.
    """
    walkers = sorted(
        path
        for path, text in _sources().items()
        if ("attrgetter(" in text or 'method_name.split(".")' in text)
        and not path.endswith("base/_engine_path.py")
    )
    assert walkers == [], (
        f"these modules walk a dotted operation path themselves: {walkers}. "
        f"Call resolve_operation or call_operation from base/_engine_path.py."
    )
    for module in ("dataset/collection.py", "netcdf/netcdf.py", "processing/runner.py"):
        assert "from pyramids.base._engine_path import" in _read(module), (
            f"src/pyramids/{module} no longer imports the shared resolver."
        )
