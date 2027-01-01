"""Guard meta-test: helpers extracted by an earlier consolidation stay adopted at their call sites.

A consolidation is uniquely easy to lose. Re-inlining a shared helper is **behaviour-preserving**,
so every behavioural test stays green while the duplication quietly comes back.

These assertions are therefore structural, not behavioural: they check that the call sites still
reach the helper, and (where the inline form has a distinctive shape) that the inline form has not
reappeared. Each test names the issue that extracted its helper; the counts are the adoption
measured when its guard landed, so a *new* call site is also surfaced rather than silently joining
the old ones.

The guards of #1982, #1983, #1984 and #1988 read the modules as syntax trees, so a renamed local, an
aliased import or a call split over several lines is still seen. They name the functions that have to
keep calling the shared home, and one more caller is fine. What they list exactly is where an inline
form may be written, with the reason. `TestTheChecksCanFail` runs each check on a module that breaks
its rule. Two parts of those pull requests are guarded where they are tested: the registry doctests
in `tests/base/test_registry_doctest_guard.py`, and the error facade in `tests/base/test_errors.py`.

Needs only the standard library and pytest, so it runs in the bare-wheel `-m core` job.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from functools import cache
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
        "netcdf/engines/_on_a_store.py": 1,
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


_ARCHIVE_SUFFIX = re.compile(r"\.?(zip|tar|tgz|gz|tar\.gz)")
_CLOUD_OPTION = re.compile(r"(AWS|GS|AZURE)_[A-Z0-9_]*[A-Z0-9]")
_EDGE = re.compile(r"max|min|[lu][lr][xy]")
_UTC_PATTERN = re.compile(r"%Y-%m-%dT%H:%M:%S\S*")


@cache
def _trees() -> dict[str, ast.Module]:
    """Map every module's path below `src/pyramids` to its syntax tree, without the vendored GDAL code."""
    return {
        path.relative_to(_SRC).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
        for path in _SRC.rglob("*.py")
        if "_vendor" not in path.relative_to(_SRC).parts
    }


@cache
def _nodes(tree: ast.AST) -> tuple[ast.AST, ...]:
    """Return every node below `tree`. Kept, because walking the whole package takes seconds."""
    return tuple(ast.walk(tree))


def _name(node: ast.AST) -> str | None:
    """Return the last part of a name, so `gdal.InvGeoTransform` and a bare `InvGeoTransform` are one."""
    name = None
    if isinstance(node, ast.Attribute):
        name = node.attr
    elif isinstance(node, ast.Name):
        name = node.id
    return name


def _is_text(node: ast.AST) -> bool:
    """Return whether `node` is a string literal."""
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _places(
    matches: Callable[[ast.AST], bool], trees: dict[str, ast.Module]
) -> dict[str, int]:
    """Count the nodes that `matches` accepts, for each module that has one."""
    counts = {
        path: sum(1 for node in _nodes(tree) if matches(node))
        for path, tree in trees.items()
    }
    return {path: count for path, count in counts.items() if count}


def _homes(name: str, trees: dict[str, ast.Module]) -> list[str]:
    """Return the module of each function called `name`, once per definition."""
    return [
        path
        for path, tree in trees.items()
        for node in _nodes(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]


def _calls(name: str, tree: ast.Module, function: str) -> bool:
    """Return whether `function` calls `name`, also under the name its module imports it as.

    Args:
        name: The shared function.
        tree: The module that `function` is in.
        function: A function or method. If several have this name, one that calls is enough. That
            covers overloads, whose stubs call nothing.

    Returns:
        False as well when the module has no such function.
    """
    names = {name} | {
        alias.asname
        for node in _nodes(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == name and alias.asname
    }
    return any(
        isinstance(node, ast.Call) and _name(node.func) in names
        for scope in _nodes(tree)
        if isinstance(scope, ast.FunctionDef) and scope.name == function
        for node in _nodes(scope)
    )


def _assert_adopted(name: str, home: str, callers: dict[str, set[str]]) -> None:
    """Assert that `name` is defined in `home` and nowhere else, and that `callers` call it.

    Args:
        name: The shared function.
        home: The module that defines it.
        callers: The functions that have to call it, by module. A module is not enough: where two
            of its functions call `name`, the one that stays would hide the one that stopped.
    """
    homes = _homes(name, _trees())
    assert homes == [home], (
        f"`{name}` is defined in {homes}. Its one home is {home}; import it from there."
    )
    lost = sorted(
        f"{module}: {function}"
        for module, functions in callers.items()
        for function in functions
        if not _calls(name, _trees()[module], function)
    )
    assert not lost, (
        f"{lost} no longer call `{name}` from {home}. A function that stopped has very likely "
        f"written the operation out again. If it was renamed or moved, change its name here."
    )


def _assert_only_in(
    matches: Callable[[ast.AST], bool], expected: dict[str, int], advice: str
) -> None:
    """Assert that the form `matches` finds is written in the `expected` modules, that many times."""
    found = _places(matches, _trees())
    assert found == expected, (
        f"{advice} It is written in {found}, and was in {expected}. If a module left the list, "
        f"take it out here as well."
    )


def _walks_frames(node: ast.AST) -> bool:
    """Match a step through the call stack."""
    return _name(node) in {"_getframe", "currentframe", "f_back"}


def _names_every_vsi_path(node: ast.AST) -> bool:
    """Match the bare prefix `"/vsi"`, which stands for every GDAL virtual path."""
    return isinstance(node, ast.Constant) and node.value == "/vsi"


def _names_a_cloud_option(node: ast.AST) -> bool:
    """Match the name of a GDAL credential option, such as `"AWS_REGION"`."""
    return _is_text(node) and bool(_CLOUD_OPTION.fullmatch(node.value))


def _inverts_a_geotransform(node: ast.AST) -> bool:
    """Match GDAL's own inverse, which answers `None` for a singular geotransform."""
    return _name(node) == "InvGeoTransform"


def _sizes_an_extent(node: ast.AST) -> bool:
    """Match `round((xmax - xmin) / size)`, also with `ceil` or `floor`, or with corners such as `lrx - ulx`."""
    division = (
        node.args[0]
        if isinstance(node, ast.Call)
        and _name(node.func) in {"round", "ceil", "floor"}
        and node.args
        else None
    )
    span = division.left if isinstance(division, ast.BinOp) else None
    if isinstance(span, ast.Call) and _name(span.func) == "abs" and span.args:
        span = span.args[0]
    return (
        isinstance(span, ast.BinOp)
        and isinstance(division.op, ast.Div)
        and isinstance(span.op, ast.Sub)
        and all(_EDGE.search(_name(end) or "") for end in (span.left, span.right))
    )


def _joins_a_mapping(node: ast.AST) -> bool:
    """Match a list of `f"{key}={value}"`, the form GDAL takes its options in."""
    parts = (
        node.elt.values
        if isinstance(node, ast.ListComp) and isinstance(node.elt, ast.JoinedStr)
        else []
    )
    return (
        len(parts) == 3
        and _is_text(parts[1])
        and parts[1].value == "="
        and _name(getattr(node.generators[0].iter, "func", None)) == "items"
    )


def _answers_a_login(node: ast.AST) -> bool:
    """Match what a module needs to send a user name and password itself."""
    return _name(node) in {
        "b64encode",
        "HTTPBasicAuthHandler",
        "HTTPPasswordMgrWithDefaultRealm",
    }


def _builds_a_request(node: ast.AST) -> bool:
    """Match a `urllib` request put together by hand."""
    return isinstance(node, ast.Call) and _name(node.func) == "Request"


def _spells_an_utc_time(node: ast.AST) -> bool:
    """Match a `strftime` pattern of an RFC 3339 time, or the offset put in place of its `Z`."""
    return _is_text(node) and (
        node.value == "+00:00" or bool(_UTC_PATTERN.fullmatch(node.value))
    )


def _reads_an_alternate(node: ast.AST) -> bool:
    """Match the key that holds the mirrors of a STAC asset."""
    return isinstance(node, ast.Constant) and node.value == "alternate"


def _tells_a_2d_box_from_a_3d_one(node: ast.AST) -> bool:
    """Match a membership test in `(4, 6)`, the two lengths a STAC bbox may have."""
    return isinstance(node, ast.Compare) and any(
        isinstance(right, (ast.Tuple, ast.List, ast.Set))
        and {getattr(item, "value", None) for item in right.elts} == {4, 6}
        for right in node.comparators
    )


def _lists_archive_suffixes(node: ast.AST) -> bool:
    """Match a collection that spells out two or more archive extensions."""
    if isinstance(node, ast.Dict):
        items = node.keys
    elif isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        items = node.elts
    else:
        items = []
    spelled = {item.value for item in items if item is not None and _is_text(item)}
    return sum(bool(_ARCHIVE_SUFFIX.fullmatch(suffix)) for suffix in spelled) >= 2


def _imports_an_archive_reader(node: ast.AST) -> bool:
    """Match an import of the standard library's zip, tar or gzip reader."""
    modules = []
    if isinstance(node, ast.Import):
        modules = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        modules = [node.module]
    return bool({"zipfile", "tarfile", "gzip"}.intersection(modules))


def test_both_halves_of_a_seam_read_share_one_cell_size():
    """`_ogc_coverages.py` sizes and snaps the two windows of a seam read with one function (#1942).

    Each step derived the cell size itself, so a thin western half gave the eastern half the wrong
    cells.
    """
    module = "dataset/_ogc_coverages.py"
    _assert_adopted(
        "_grid_resolution", module, {module: {"_window_sizes", "_align_to_sizes"}}
    )


def test_a_box_is_turned_into_a_window_by_window_from_bounds():
    """`read_part` and the cutline crop size their window with `Window.from_bounds` (#1946).

    `read_part` computed it from two corners, which is wrong on a sheared raster. `GeoTransform` has
    a `from_bounds` too, so the class is part of what is looked for.
    """
    for module, function in (
        ("dataset/engines/cog.py", "read_part"),
        ("dataset/engines/spatial.py", "_cutline_window_bounds"),
    ):
        called = {
            ast.unparse(node.func)
            for scope in _nodes(_trees()[module])
            if isinstance(scope, ast.FunctionDef) and scope.name == function
            for node in _nodes(scope)
            if isinstance(node, ast.Call)
        }
        assert "Window.from_bounds" in called, (
            f"`{function}` in {module} no longer calls `Window.from_bounds` (#1946)."
        )


def test_world_coordinates_become_indices_through_one_inverse():
    """Only `GeoTransform` inverts a geotransform, and `sample` indexes through the cell engine (#1958).

    GDAL answers `None` for a geotransform that has no inverse. `sample` did the arithmetic itself
    and returned plausible values for one. `GeoTransform` raises.
    """
    _assert_adopted(
        "_rowcol_indices",
        "dataset/engines/cell.py",
        {"dataset/engines/analysis.py": {"sample"}},
    )
    _assert_only_in(
        _inverts_a_geotransform,
        {"dataset/transform.py": 1},
        "Invert a geotransform with `GeoTransform` from dataset/transform.py (#1958).",
    )


def test_creation_options_are_merged_in_one_place():
    """The GTiff and the COG writer combine defaults and user options with `merge_options` (#1949).

    The GTiff writer joined the two lists by hand, and a user's `COMPRESS` was lost. The list form
    `KEY=VALUE` is written by the options module and in three other places:

    - `base/_io.py`: open options, which GDAL takes in the same form
    - `cli_dataset_export.py`: turns the parsed `--creation-option` tokens back into a list
    - `netcdf/netcdf.py`: prints the dimension sizes in a `repr`
    """
    _assert_adopted(
        "merge_options",
        "dataset/cog/options.py",
        {
            "dataset/engines/cog.py": {"to_cog"},
            "dataset/ops/io.py": {"_build_creation_options"},
        },
    )
    _assert_only_in(
        _joins_a_mapping,
        {
            "base/_io.py": 1,
            "cli_dataset_export.py": 1,
            "dataset/cog/options.py": 1,
            "netcdf/netcdf.py": 1,
        },
        "Turn creation options into GDAL's list with `to_gdal_options` (#1949).",
    )


def test_a_service_login_is_sent_by_the_shared_request_builder():
    """Every OGC reader builds its request with `discovery_request` (#1953).

    The WCS reader waited for the server to ask for the login, and a server that answers 403 never
    asks. Two modules build a request of their own, and neither sends a login:

    - `base/remote.py`: asks S3 for the region of a bucket
    - `stac/_loader.py`: asks for the type of an asset with `HEAD`, or for one byte if that is refused
    """
    _assert_adopted(
        "discovery_request",
        "base/_ogc_api.py",
        {
            "dataset/_wcs.py": {"_http_get"},
            "feature/_read.py": {"_vts_request", "_read_remote_geojson_staged"},
            "feature/_wfs.py": {"_get_capabilities"},
        },
    )
    _assert_only_in(
        _answers_a_login,
        {"base/_ogc_api.py": 1},
        "Send a user name and password with `discovery_request` (#1953).",
    )
    _assert_only_in(
        _builds_a_request,
        {"base/_ogc_api.py": 1, "base/remote.py": 1, "stac/_loader.py": 2},
        "Build the request to a service with `discovery_request` (#1953).",
    )


def test_an_rfc3339_time_is_spelled_in_one_place():
    """STAC times are read and written by the pair in `base/_stac_item.py` (#1954).

    `_to_iso` left the offset out, which RFC 3339 requires. Two modules spell a time themselves:

    - `base/_cf_history.py`: stamps the CF `history` attribute, which is not a STAC field
    - `dataset/_stac.py`: `_item_datetime` reads the time of an Item to group by solar day
    """
    for name, function in (
        ("parse_rfc3339", "_timestamp_column"),
        ("format_rfc3339", "_from_arrow"),
    ):
        _assert_adopted(
            name,
            "base/_stac_item.py",
            {"dataset/_stac.py": {"_to_iso"}, "stac/_geoparquet.py": {function}},
        )
    _assert_only_in(
        _spells_an_utc_time,
        {"base/_cf_history.py": 1, "base/_stac_item.py": 3, "dataset/_stac.py": 1},
        "Read and write a STAC time with `parse_rfc3339` and `format_rfc3339` (#1954).",
    )


def test_an_extent_is_divided_into_cells_by_grid_size():
    """`grid_size` refuses a resolution that is not positive and never returns zero cells (#1956, #1957).

    The STAC builder and `resample` divided themselves: the first put a whole cube on one pixel, the
    second asked GDAL for a raster without rows. Four modules still divide, and each checks its
    input or rounds in another way:

    - `dataset/ops/interpolate.py`: raises for a wrong `cell_size` by name, then rounds the same way
    - `dataset/ops/rasterize.py`: rounds up to cover the features, or counts cells already snapped
    - `feature/tessellation.py`: rounds up, so that the fishnet covers its bounds
    - `netcdf/ugrid/interpolation.py`: rounds up, so that the grid covers the mesh
    """
    _assert_adopted(
        "grid_size",
        "base/_grid.py",
        {
            "base/_coverage.py": {"read_size"},
            "dataset/_stac.py": {"_resolve_target_grid"},
            "dataset/_wms.py": {"_output_size"},
            "dataset/engines/spatial.py": {
                "resample",
                "_reproject_with_ReprojectImage",
            },
        },
    )
    _assert_only_in(
        _sizes_an_extent,
        {
            "dataset/ops/interpolate.py": 2,
            "dataset/ops/rasterize.py": 4,
            "feature/tessellation.py": 2,
            "netcdf/ugrid/interpolation.py": 2,
        },
        "Divide an extent into cells with `grid_size` from base/_grid.py (#1956).",
    )


def test_resample_scales_the_whole_geotransform():
    """`resample` changes the cell size with `GeoTransform.scaled` (#1957).

    It scaled the two cell sizes and left the shear, which cut a sheared raster off.
    """
    _assert_adopted(
        "scaled",
        "dataset/transform.py",
        {"dataset/engines/spatial.py": {"resample"}},
    )


def test_the_blamed_frame_is_found_in_one_place():
    """Only `base/_stacklevel.py` walks the call stack to find the caller of a warning (#1961).

    Six modules had a copy, and four of them blamed pyramids itself on a lower-case drive letter.
    """
    _assert_adopted(
        "_caller_stacklevel",
        "base/_stacklevel.py",
        {
            "dataset/engines/analysis.py": {"_resolve_combined_no_data", "extract"},
            "dataset/engines/io.py": {
                "recreate_overviews",
                "_overview_dataset_from_file",
            },
            "dataset/ops/io.py": {"_warn_if_driver_narrows_dtype"},
            "netcdf/engines/_along_dim.py": {"apply", "_carry_auxiliaries"},
            "netcdf/engines/interop.py": {
                "_warn_not_decoded",
                "_warn_not_encoded",
                "_data_vars_from_arrays",
            },
            "netcdf/ugrid/partitions.py": {"_combine_variables"},
        },
    )
    _assert_only_in(
        _walks_frames,
        {"base/_stacklevel.py": 2},
        "Find the caller of a warning with `_caller_stacklevel` (#1961).",
    )


def test_a_virtual_path_is_recognised_by_is_vsi():
    """`is_remote` and the archive reader ask `is_vsi` whether GDAL owns a path (#1969).

    Each had its own test, and five of GDAL's handlers were taken for local paths. Five modules look at
    the start of a path only. They did so before `is_vsi` was written. It also accepts a path inside
    a connection string such as `NETCDF:"/vsimem/a.nc"`, so using it would change what they do:

    - `base/_file_manager.py`: compares a virtual path as it is written, and a local one in one spelling
    - `dataset/cog/validate.py`: asks GDAL whether a virtual file exists, and the disk otherwise
    - `dataset/cog/write.py`: does not look for the parent folder of a virtual path
    - `netcdf/ugrid/_drivers.py`, `netcdf/ugrid/dataset.py`: leave a virtual path to GDAL
    """
    _assert_adopted(
        "is_vsi",
        "base/remote.py",
        {"base/remote.py": {"is_remote"}, "base/_io.py": {"_is_resolved_vsi"}},
    )
    _assert_only_in(
        _names_every_vsi_path,
        {
            "base/_file_manager.py": 1,
            "dataset/cog/validate.py": 1,
            "dataset/cog/write.py": 1,
            "netcdf/ugrid/_drivers.py": 4,
            "netcdf/ugrid/dataset.py": 3,
        },
        "Ask `is_vsi` from base/remote.py whether a path is virtual (#1969).",
    )


def test_every_opener_resolves_its_path_and_brands_its_error():
    """The three openers of the file managers share two steps with `read_file` (#1967).

    They called GDAL directly, so they could not open an archive that `Dataset.read_file` opens.
    """
    openers = {"gdal_raster_open", "gdal_mdarray_open", "ogr_open"}
    for name in ("_resolve_read_path", "_raise_open_error"):
        _assert_adopted(
            name,
            "base/_io.py",
            {"base/_io.py": {"read_file"}, "base/_file_manager.py": openers},
        )


def test_cloud_credentials_become_gdal_options_in_one_place():
    """`configure` renders its credentials with `CloudConfig.as_gdal_config` (#1965).

    It mapped the names itself and set `AWS_REGION` only, so an old `AWS_DEFAULT_REGION` stayed.
    """
    _assert_adopted(
        "as_gdal_config",
        "base/remote.py",
        {"base/_configure.py": {"configure"}, "stac/signers.py": {"gdal_env"}},
    )
    spelled = set(_places(_names_a_cloud_option, _trees()))
    assert spelled == {"base/remote.py"}, (
        f"GDAL's credential options are named in {sorted(spelled)}. Build a `CloudConfig` and call "
        f"`as_gdal_config`, which knows the options that have to be set together (#1965)."
    )


def test_the_box_of_a_stac_item_is_read_in_one_place():
    """`base/_stac_item.py` decides what an Item without a usable bbox means (#1977).

    Three copies decided it, so `to_geoparquet` wrote an Item that `from_stac` refused.
    """
    home = "base/_stac_item.py"
    _assert_adopted(
        "item_horizontal_bounds",
        home,
        {
            "dataset/_stac.py": {"_item_intersects_bbox", "_item_centroid_lon"},
            "stac/_geoparquet.py": {"_item_geometry", "_bbox_column"},
        },
    )
    _assert_adopted(
        "checked_item_bbox", home, {"stac/_geoparquet.py": {"_bbox_column"}}
    )
    _assert_adopted(
        "horizontal_bounds",
        home,
        {"dataset/_stac.py": {"_validate_lonlat_bbox", "_item_intersects_bbox"}},
    )
    _assert_only_in(
        _tells_a_2d_box_from_a_3d_one,
        {home: 1},
        "Reduce a STAC bbox with `horizontal_bounds` or `item_horizontal_bounds` (#1977).",
    )


def test_the_mirror_of_a_stac_asset_is_chosen_in_one_place():
    """Every reader of a STAC asset picks its location with `preferred_asset_source` (#1978).

    Only `load_asset` could read a mirror. `dataset/_stac.py` names the key once, for the option
    `alternate=` of `from_point`.
    """
    _assert_adopted(
        "preferred_asset_source",
        "base/_stac_item.py",
        {
            "dataset/_stac.py": {"_resolve_asset_href"},
            "stac/_loader.py": {"_resolve_asset"},
        },
    )
    _assert_only_in(
        _reads_an_alternate,
        {"base/_stac_item.py": 1, "dataset/_stac.py": 1},
        "Read a mirror with `preferred_asset_source` from base/_stac_item.py (#1978).",
    )


def test_the_archive_extensions_are_listed_in_one_place():
    """`base/remote.py` maps an extension to its handler, and every matcher derives from it (#1950, #1951).

    Six tables answered the question, and `.tgz` was on some of them only. Two modules list
    extensions for another purpose:

    - `base/_io.py`: the values of `kind=`, and the names a tar file with a named member may have
    - `_resource.py`: the endings to take off a file name before its real extension is read, and the
      kinds of archive that hold more than one file
    """
    _assert_adopted(
        "_infer_archive_kind",
        "base/_io.py",
        {
            "_resource.py": {"_is_archive"},
            "base/_io.py": {"_is_zip", "_is_gzip", "_is_tar"},
            "io/sniff.py": {"load_resource"},
        },
    )
    _assert_only_in(
        _lists_archive_suffixes,
        {"_resource.py": 2, "base/_io.py": 2, "base/remote.py": 1},
        "Ask `_infer_archive_kind`, or derive the list from `_ARCHIVE_EXT_TO_VSI` (#1950).",
    )


def test_archives_are_opened_by_two_modules():
    """`base/_io.py` reads the members of an archive, and `io/sniff.py` extracts one (#1952).

    `load_resource` knew zip only and returned a tar file as bytes, where `read_resource` opened it.
    """
    _assert_adopted("_load_archive", "io/sniff.py", {"io/sniff.py": {"load_resource"}})
    _assert_only_in(
        _imports_an_archive_reader,
        {"base/_io.py": 3, "io/sniff.py": 1},
        "Open an archive with the functions of base/_io.py (#1952).",
    )


class TestTheChecksCanFail:
    """Each check reports a module that writes its operation out, and leaves similar code alone."""

    @pytest.mark.parametrize(
        "matches, inline, similar",
        [
            (_walks_frames, "frame = sys._getframe(1)", "frame = data_frame"),
            (
                _names_every_vsi_path,
                'virtual = path.startswith("/vsi")',
                'in_memory = path.startswith("/vsimem/")',
            ),
            (
                _names_a_cloud_option,
                'gdal.SetConfigOption("AWS_REGION", region)',
                'raise ValueError("AWS_REGION is not set")',
            ),
            (
                _names_a_cloud_option,
                'gdal.SetConfigOption("AWS_S3_ENDPOINT", host)',
                'prefix = "AWS_"',
            ),
            (
                _inverts_a_geotransform,
                "inverse = gdal.InvGeoTransform(geo)",
                "inverse = transform.inverse()",
            ),
            (
                _sizes_an_extent,
                "columns = int(np.ceil(abs(xmax - xmin) / size))",
                "column = math.floor((x - xmin) / size)",
            ),
            (
                _sizes_an_extent,
                "rows = max(1, round((ymax - ymin) / size))",
                "centre = round((ymax + ymin) / 2)\nrows = round((ymax - ymin) * density)",
            ),
            (
                _sizes_an_extent,
                "cols = int(np.round(abs(lrx - ulx) / x_res))",
                "column = math.floor((maxx - origin_x) / tile_span)",
            ),
            (
                _joins_a_mapping,
                'options = [f"{k}={v}" for k, v in extra.items()]',
                'labels = [f"{k}: {v}" for k, v in extra.items()]',
            ),
            (
                _answers_a_login,
                "opener.add_handler(HTTPBasicAuthHandler(manager))",
                "service = OgcService(url, auth=auth)",
            ),
            (
                _builds_a_request,
                "request = urllib.request.Request(\n    url,\n)",
                "request = discovery_request(url, auth)",
            ),
            (
                _spells_an_utc_time,
                'text = moment.strftime("%Y-%m-%dT%H:%M:%SZ")',
                'text = moment.strftime("%Y-%m-%d")',
            ),
            (
                _spells_an_utc_time,
                'when = datetime.fromisoformat(text.replace("Z", "+00:00"))',
                "when = parse_rfc3339(text)",
            ),
            (
                _reads_an_alternate,
                'mirrors = asset["alternate"]',
                "source = preferred_asset_source(asset, alternate)",
            ),
            (
                _tells_a_2d_box_from_a_3d_one,
                "bad = len(bbox) not in (4, 6)",
                "bad = len(bbox) != 4",
            ),
            (
                _tells_a_2d_box_from_a_3d_one,
                "bad = n not in (4, 6)",
                "even = n in (2, 4)",
            ),
            (
                _lists_archive_suffixes,
                'ARCHIVES = {".zip", ".tgz"}',
                'RASTERS = {".tif", ".nc", ".zip"}',
            ),
            (_imports_an_archive_reader, "import tarfile", "import tempfile"),
            (
                _imports_an_archive_reader,
                "from zipfile import ZipFile",
                "from pathlib import Path",
            ),
        ],
    )
    def test_an_inline_form_is_found(self, matches, inline, similar):
        """The check matches the operation, and not a statement that only looks like it.

        Args:
            matches: The check.
            inline: A statement that writes the operation out.
            similar: A statement the check has to leave alone.
        """
        trees = {"new.py": ast.parse(inline), "other.py": ast.parse(similar)}
        assert _places(matches, trees) == {"new.py": 1}

    def test_vendored_code_is_not_read(self, tmp_path, monkeypatch):
        """A built wheel carries GDAL's own utilities in `_vendor`, which follow other rules.

        Args:
            tmp_path: Stands in for `src/pyramids`.
            monkeypatch: Points the scan at it.
        """
        for module in ("own.py", "_vendor/osgeo_utils/theirs.py"):
            (tmp_path / module).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / module).touch()
        monkeypatch.setattr(f"{__name__}._SRC", tmp_path)
        assert list(_trees.__wrapped__()) == ["own.py"]

    def test_a_second_definition_is_found(self):
        """A copy of a shared function is reported next to the original."""
        copy = ast.parse("class Reader:\n    def grid_size(self):\n        return 1\n")
        homes = _homes("grid_size", {**_trees(), "new.py": copy})
        assert homes == ["base/_grid.py", "new.py"]

    def test_a_call_is_seen_under_the_name_it_is_imported_as(self):
        """An alias does not hide a caller, and a function that only mentions the name is none."""
        module = ast.parse(
            "from pyramids.base._grid import grid_size as size\n"
            "def caller():\n    return size(1, 2)\n"
            "def bystander():\n    return size\n"
        )
        assert _calls("grid_size", module, "caller")
        assert not _calls("grid_size", module, "bystander")
        assert not _calls("grid_size", module, "missing")

    def test_a_home_that_moved_and_a_caller_that_stopped_are_reported(self):
        """`_assert_adopted` fails for a wrong home, and for a function that does not call it.

        `resample` in the same module calls `grid_size`, and does not cover for `to_crs`.
        """
        with pytest.raises(AssertionError, match="Its one home is base/crs.py"):
            _assert_adopted("grid_size", "base/crs.py", {})
        with pytest.raises(
            AssertionError, match=r"spatial.py: to_crs'\] no longer call"
        ):
            _assert_adopted(
                "grid_size",
                "base/_grid.py",
                {"dataset/engines/spatial.py": {"resample", "to_crs"}},
            )

    def test_an_exception_that_is_gone_is_reported(self):
        """`_assert_only_in` fails when a listed module no longer has the form."""
        with pytest.raises(AssertionError, match="take it out here as well"):
            _assert_only_in(
                _inverts_a_geotransform,
                {"dataset/transform.py": 1, "base/crs.py": 1},
                "Use the shared form.",
            )
