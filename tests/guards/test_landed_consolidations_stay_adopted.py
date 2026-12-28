"""Guard meta-test: helpers extracted by an earlier consolidation stay adopted at their call sites.

A consolidation is uniquely easy to lose. Re-inlining a shared helper is **behaviour-preserving**,
so every behavioural test stays green while the duplication quietly comes back.

These assertions are therefore structural, not behavioural: they check that the call sites still
reach the helper, and (where the inline form has a distinctive shape) that the inline form has not
reappeared. Each test names the issue that extracted its helper; the counts are the adoption
measured when its guard landed, so a *new* call site is also surfaced rather than silently joining
the old ones.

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


def test_the_seam_split_lives_only_in_base_bbox():
    """`base/_bbox.py` is the only module that cuts a longitude interval at 180 degrees (#2040).

    The inline form returns the two halves as a pair whose first element ends at `180.0` and whose
    second starts at `-180.0`. The OGC readers also name both numbers, but only to snap halves that
    `split_antimeridian` already cut to their pixel grid, so the pin is the bare pair.
    """
    inline = "180.0),(-180.0,"
    offenders = sorted(
        path
        for path, text in _sources().items()
        if inline in "".join(text.split()) and not path.endswith("base/_bbox.py")
    )
    assert not offenders, (
        f"these modules cut a longitude interval at the seam themselves: {offenders}. Use "
        f"`split_lon_interval` or `split_antimeridian` from pyramids.base._bbox (#2040)."
    )

    stac = _read("dataset/_stac.py")
    assert stac.count("split_lon_interval(") == 2, (
        f"dataset/_stac.py calls split_lon_interval {stac.count('split_lon_interval(')} time(s), "
        f"not the 2 of its longitude-overlap test."
    )


def test_the_bbox_tuple_is_spelled_only_where_it_is_declared():
    """Every signature names `Bbox`; only `base/_bbox.py` spells the four floats out (#2041).

    A signature that spells the tuple looks like all the others, so one that accepts more than they
    do goes unnoticed. The lines are joined before the search, so a wrapped annotation counts too.
    """
    raw = "tuple[float,float,float,float]"
    offenders = []
    for path, text in _sources().items():
        if raw not in "".join(text.split()) or path.endswith("base/_bbox.py"):
            continue
        lines = [
            number
            for number, line in enumerate(text.splitlines(), start=1)
            if raw in "".join(line.split())
        ]
        offenders += [f"{path}:{number}" for number in lines] or [f"{path} (wrapped)"]
    assert not offenders, (
        f"the bbox tuple is spelled out at {sorted(offenders)}. Import `Bbox` from "
        f"pyramids.base._bbox instead (#2041)."
    )


def test_the_signatures_that_also_take_a_list_are_known():
    """A bbox parameter that accepts a list too is a decision, so a new one has to be recorded here.

    `base/_bbox.py` says which members accept `Bbox | list[float]` and why. The counts are the ones
    measured when #2041 landed.
    """
    widened = {
        path.removeprefix("src/pyramids/"): text.count(": Bbox | list[float]")
        for path, text in _sources().items()
        if ": Bbox | list[float]" in text
    }
    assert widened == {
        "dataset/collection.py": 1,
        "dataset/engines/io.py": 1,
        "dataset/engines/spatial.py": 3,
        "feature/_read.py": 1,
        "feature/collection.py": 2,
        "netcdf/engines/selection.py": 4,
        "netcdf/netcdf.py": 3,
        "netcdf/ugrid/engines/selection.py": 1,
        "netcdf/ugrid/engines/spatial.py": 1,
    }, (
        "the set of bbox parameters that also accept a list changed. If that is intended, convert "
        "the list at the boundary and update the counts; otherwise annotate the parameter `Bbox`."
    )


def test_xml_text_is_escaped_by_the_standard_library():
    """The WCS and WMS readers use `xml.sax.saxutils.escape`, not their own replacement chain (#2043).

    Both had a private copy of the three replacements. The chain always replaces the ampersand by
    its entity, so that entity in the source is what gives a hand-written escaper away.
    """
    offenders = sorted(path for path, text in _sources().items() if "&amp;" in text)
    assert not offenders, (
        f"these modules escape XML by hand: {offenders}. Import `escape` from xml.sax.saxutils, or "
        f"`quoteattr` for an attribute value (#2043)."
    )

    for module, calls in (("dataset/_wcs.py", 5), ("dataset/_wms.py", 5)):
        text = _read(module)
        assert "from xml.sax.saxutils import escape  # nosec B406" in text, module
        assert text.count("{escape(") == calls, (
            f"{module} escapes {text.count('{escape(')} descriptor value(s), not {calls}. Every "
            f"text value in the descriptor has to go through `escape`."
        )


def test_the_vector_metadata_readers_share_one_path_check():
    """`list_layers`, `feature_count` and `feature_info` resolve paths with one helper (#2044).

    The helper raises the only `no file at` error in the package. A second one means a reader has
    started checking its path itself.
    """
    raising = {
        path: text.count(': no file at {')
        for path, text in _sources().items()
        if ': no file at {' in text
    }
    assert raising == {"src/pyramids/feature/_read.py": 1}, (
        f"the missing-file check is written out in {raising}. Call `_resolve_vector_path` (#2044)."
    )

    read = _read("feature/_read.py")
    for caller in ("list_layers", "feature_count", "feature_info"):
        assert f'_resolve_vector_path(path, "{caller}")' in read, (
            f"feature/_read.py: {caller} no longer resolves its path with `_resolve_vector_path`."
        )


def test_scratch_vector_layers_come_from_the_ogr_bridge():
    """Only `feature/_ogr.py` creates an in-memory OGR datasource (#2045).

    `scratch_layer` closes the datasource when its block ends. A datasource created by hand is
    released whenever its last reference goes, which nothing states or checks.
    """
    creators = sorted(
        p for p, text in _sources().items() if ".CreateDataSource(" in text
    )
    assert creators == ["src/pyramids/feature/_ogr.py"], (
        f"an OGR datasource is created by hand in {creators}. Use `scratch_layer` from "
        f"pyramids.feature._ogr (#2045)."
    )

    vectorize = _read("dataset/engines/vectorize.py")
    calls = vectorize.count("_feature_ogr.scratch_layer(")
    assert calls == 2, (
        f"engines/vectorize.py uses scratch_layer {calls} time(s), not the 2 of polygonize and "
        f"contour."
    )


def test_nothing_below_the_stac_package_imports_it():
    """`pyramids.stac` imports `pyramids.dataset`, and never the other way round (#2046).

    Its `__init__` loads the asset readers, which need `Dataset`, so an import in the other
    direction is a cycle that only works inside a function. `dataset/_stac.py` had 14 of those.
    The one left is the catalog search of `from_point`. `cli_stac.py` is a command on top of the
    package, so it may import it.
    """
    package = "src/pyramids/stac/"
    imports = [
        f"{path}: {line.strip()}"
        for path, text in sorted(_sources().items())
        if not path.startswith(package) and path != "src/pyramids/cli_stac.py"
        for line in text.splitlines()
        if line.strip().startswith(("from pyramids.stac", "import pyramids.stac"))
    ]
    assert imports == [
        "src/pyramids/dataset/_stac.py: from pyramids.stac.search import search"
    ], (
        f"modules below pyramids.stac import it: {imports}. Code that both sides need belongs in "
        f"pyramids.base (reading an Item) or pyramids.dataset (building from it) (#2046)."
    )


def test_the_stac_builder_imports_at_module_scope():
    """`dataset/_stac.py` has two function-scope imports, one per real cycle (#2046)."""
    inline = [
        line.strip()
        for line in _read("dataset/_stac.py").splitlines()
        if line.startswith("    ")
        and line.strip().startswith(("from pyramids", "import "))
    ]
    typing_only = "from pyramids.dataset.collection import DatasetCollection"
    assert sorted(inline) == [
        typing_only,
        typing_only,
        "from pyramids.stac.search import search",
    ], f"unexpected indented imports in dataset/_stac.py: {inline}"


def test_raster_and_mesh_items_share_their_writers():
    """`to_stac_item` and `mesh_to_stac_item` build footprint and `proj:` block with one code path.

    The mesh form decided on the footprint and wrote the `proj:` fields itself (#2047), so the two
    could describe one area differently. Each writer is defined once and called by both.
    """
    stac = _read("dataset/_stac.py")
    for writer in ("_resolve_footprint(", "_proj_fields(", "_asset_record("):
        definitions = stac.count(f"def {writer}")
        calls = stac.count(writer) - definitions
        assert (definitions, calls) == (1, 2), (
            f"dataset/_stac.py defines {writer[:-1]} {definitions} time(s) and calls it {calls} "
            f"time(s); the raster and the mesh builder should each call the one definition."
        )

    for field in ('"proj:epsg"', '"proj:bbox"'):
        assert stac.count(field) == 1, (
            f"dataset/_stac.py writes {field} in {stac.count(field)} places; `_proj_fields` is its "
            f"only writer (#2047)."
        )


def test_the_stac_entry_points_resolve_their_option_objects():
    """Each group of STAC keywords is turned into its object once per entry point (#2048).

    `search` and `item_search` share one resolving function, and so do the three downloads. A
    `sortby=sortby` in `stac/search.py` means that the seven search keywords are being threaded
    through by hand again.
    """
    expected = {
        "stac/search.py": {"SearchCriteria": 1},
        "stac/collections.py": {"SearchCriteria": 1},
        "stac/download.py": {"AssetSelection": 1, "DownloadPolicy": 1},
        "dataset/engines/io.py": {"ItemTime": 1, "ItemAsset": 1},
        "netcdf/ugrid/engines/io.py": {"ItemTime": 1, "ItemAsset": 1},
    }
    for module, groups in expected.items():
        text = "".join(_read(module).split())
        for group, calls in groups.items():
            keyword = {
                "SearchCriteria": "criteria",
                "AssetSelection": "selection",
                "DownloadPolicy": "policy",
                "ItemTime": "time",
                "ItemAsset": "asset",
            }[group]
            found = text.count(f'resolve_options({keyword},{group},"{keyword}",')
            assert found == calls, (
                f"{module} resolves {group} at {found} place(s), not {calls}. Every entry point "
                f"has to accept the object and the separate keywords through `resolve_options`."
            )

    search = _read("stac/search.py")
    assert "sortby=sortby" not in search, (
        "stac/search.py passes the search keywords on one by one; pass `criteria=` instead (#2048)."
    )
    assert search.count("_resolve_criteria(") == 3, (
        "`search` and `item_search` should each call the one `_resolve_criteria` (#2048)."
    )


def test_the_raster_ogc_readers_share_their_output_tail():
    """Reprojecting and writing a fetched raster is done by `finish_read` only (#2049).

    The WCS, WMS, WMTS and OGC API readers each composed it themselves. The inline form is a
    `to_crs` or `to_file` call in a reader, so neither may appear in one.
    """
    calls = {
        "dataset/_wcs.py": 1,
        "dataset/_wms.py": 2,
        "dataset/_ogc_coverages.py": 1,
    }
    for module, expected in calls.items():
        text = _read(module)
        inline = [call for call in (".to_crs(", ".to_file(") if call in text]
        assert not inline, (
            f"{module} calls {inline} itself; let `finish_read` reproject and write (#2049)."
        )
        found = text.count("finish_read(")
        assert found == expected, (
            f"{module} calls finish_read {found} time(s), not {expected}."
        )


def test_the_ogc_readers_receive_their_options_as_objects():
    """The six OGC factories build the option objects, and the readers behind them take those (#2049).

    Every factory exists twice: the public method and the private reader it calls. The reader used
    to repeat the whole signature. It now takes one object per group of keywords, so a group that is
    spelled out in a reader again is the duplication coming back.
    """
    factories = {"dataset/dataset.py": 4, "feature/collection.py": 2}
    for module, expected in factories.items():
        found = _read(module).count("resolve_service(endpoint, auth, timeout)")
        assert found == expected, (
            f"{module} resolves the service in {found} factories, not {expected}."
        )

    windows = _read("dataset/dataset.py").count("window=resolve_window(bbox, ")
    assert windows == 4, (
        f"dataset/dataset.py resolves the window in {windows} factories, not 4."
    )
    outputs = _read("dataset/dataset.py").count(
        "output=resolve_output(output, output_crs, resample)"
    )
    assert outputs == 4, (
        f"dataset/dataset.py resolves the output in {outputs} factories, not 4."
    )

    readers = (
        "dataset/_wcs.py",
        "dataset/_wms.py",
        "dataset/_ogc_coverages.py",
        "feature/_wfs.py",
        "feature/_oapif.py",
    )
    for module in readers:
        name = "from_ogc_features" if module.endswith("_oapif.py") else "from_"
        for definition in _read(module).split(f"\ndef {name}")[1:]:
            signature = definition.partition(") -> ")[0]
            assert "service: OgcService" in signature, module
            assert "timeout:" not in signature, (
                f"{module} takes the timeout next to the service; read it from the service (#2049)."
            )
            if module.startswith("dataset/"):
                assert "window: OgcWindow" in signature, module
                assert "resolution:" not in signature, (
                    f"{module} takes the resolution next to the window; read it from the window."
                )
                assert "output: OgcOutput" in signature, module
                assert "resample:" not in signature, (
                    f"{module} takes the resampling next to the output; read it from the output."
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
