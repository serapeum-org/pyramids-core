"""Each STAC entry point gives one answer for separate keywords and for the option objects."""

from __future__ import annotations

import dataclasses
import inspect
import sys
import types
import typing

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.stac import (
    AssetSelection,
    DownloadPolicy,
    ItemAsset,
    ItemTime,
    SearchCriteria,
    download_collection,
    download_item,
    download_item_collection,
    item_search,
    search,
    search_collections,
)
from pyramids.stac.search import SearchKeywords

pytestmark = pytest.mark.core

CRITERIA = {
    "bbox": (11.0, 46.0, 11.2, 46.2),
    "datetime": "2023-06/2023-08",
    "query": {"eo:cloud_cover": {"lt": 20}},
    "filter": {"op": "=", "args": [{"property": "platform"}, "s2a"]},
    "sortby": "-datetime",
    "fields": {"include": ["id"]},
    "limit": 50,
}
SELECTION = {"include": ["B04"], "exclude": ["B01"], "alternate_assets": ["s3"]}
POLICY = {
    "s3_requester_pays": True,
    "file_name_strategy": "key",
    "error_strategy": "keep",
    "fail_fast": True,
    "warn": False,
    "max_concurrent": 4,
}
TIME = {
    "datetime": None,
    "start_datetime": "2023-01-01T00:00:00Z",
    "end_datetime": "2023-02-01T00:00:00Z",
}


class _Client:
    """A `pystac_client.Client` that records what it was asked."""

    def __init__(self):
        self.asked: list[tuple[str, dict]] = []

    def conforms_to(self, _conformance_class) -> bool:
        return True

    def search(self, **kwargs):
        self.asked.append(("search", kwargs))
        return types.SimpleNamespace(item_collection=lambda: "ITEMS")

    def collection_search(self, **kwargs):
        self.asked.append(("collection_search", kwargs))
        return types.SimpleNamespace(collections_as_dicts=lambda: iter([{"id": "c"}]))


@pytest.fixture
def pystac_client_stub(monkeypatch):
    """Stand in for `pystac_client`, so that the searches run without the extra."""
    module = types.ModuleType("pystac_client")
    module.ConformanceClasses = types.SimpleNamespace(
        FILTER="f", COLLECTION_SEARCH="c", COLLECTION_SEARCH_FREE_TEXT="t"
    )
    monkeypatch.setitem(sys.modules, "pystac_client", module)
    for name in ("pyramids.stac.search", "pyramids.stac.collections"):
        monkeypatch.setattr(
            sys.modules[name], "import_pystac_client", lambda *_a, **_k: None
        )


def _run_search(function, **kwargs) -> tuple[str, dict]:
    """The request one search function sends for these arguments."""
    client = _Client()
    positional = () if function is search_collections else ("sentinel-2-l2a",)
    function(client, *positional, **kwargs)
    ((method, asked),) = client.asked
    return method, asked


@pytest.mark.usefixtures("pystac_client_stub")
@pytest.mark.parametrize("function", [search, item_search, search_collections])
class TestSearches:
    """`search`, `item_search` and `search_collections` take `SearchCriteria`."""

    def test_both_forms_send_the_same_request(self, function):
        separate = _run_search(function, **CRITERIA)
        grouped = _run_search(function, criteria=SearchCriteria(**CRITERIA))
        assert grouped == separate
        assert {name: separate[1][name] for name in CRITERIA} == CRITERIA

    def test_the_defaults_send_the_same_request(self, function):
        assert _run_search(function) == _run_search(function, criteria=SearchCriteria())

    def test_an_option_outside_the_group_combines_with_it(self, function):
        cap = "max_collections" if function is search_collections else "max_items"
        criteria = SearchCriteria(limit=5)
        _, asked = _run_search(function, criteria=criteria, **{cap: 3})
        assert (asked["limit"], asked[cap]) == (5, 3)

    def test_both_forms_at_once_are_refused(self, function):
        with pytest.raises(ValueError, match="criteria= or .* not both; got limit="):
            _run_search(function, criteria=SearchCriteria(), limit=5)


@pytest.mark.usefixtures("pystac_client_stub")
@pytest.mark.parametrize("function", [search, item_search])
class TestTheKeywordsOfAnItemSearch:
    """`search` and `item_search` take the criteria as typed keywords, not as named parameters."""

    def test_the_signature_stays_reviewable(self, function):
        """SonarCloud allows 13 parameters, and `criteria` was the fourteenth."""
        assert len(inspect.signature(function).parameters) <= 13

    @pytest.mark.parametrize("name", ["bboxx", "prefix", "group", "given", "keyword"])
    def test_an_unknown_keyword_is_refused_by_name(self, function, name):
        """The last four are parameters of `resolve_options`, which must not receive them."""
        message = (
            rf"^{function.__name__}\(\) got an unexpected keyword argument '{name}'$"
        )
        with pytest.raises(TypeError, match=message):
            _run_search(function, **{name: "x"})

    @pytest.mark.parametrize("name", list(CRITERIA))
    def test_each_keyword_works_alone(self, function, name):
        _, asked = _run_search(function, **{name: CRITERIA[name]})
        assert {key: asked[key] for key in CRITERIA} == {
            **dict.fromkeys(CRITERIA),
            name: CRITERIA[name],
        }


def test_the_search_keywords_are_the_fields_of_the_criteria():
    """A field without its keyword, or the other way round, would work in one form only."""
    keywords = typing.get_type_hints(SearchKeywords)
    assert keywords == typing.get_type_hints(SearchCriteria)


@pytest.mark.usefixtures("pystac_client_stub")
@pytest.mark.parametrize("function", [search, item_search])
def test_a_bbox_in_the_criteria_still_excludes_intersects(function):
    """The two areas are exclusive however the bbox was given."""
    criteria = SearchCriteria(bbox=(0, 0, 1, 1))
    with pytest.raises(ValueError, match="mutually exclusive"):
        _run_search(function, criteria=criteria, intersects={"type": "Point"})


@pytest.fixture
def downloads(monkeypatch) -> list[tuple]:
    """Stand in for `stac_asset` and record each download it is asked for."""
    asked: list[tuple] = []

    class _Strategy:
        """An enum lookup that answers with the member's name."""

        def __class_getitem__(cls, name):
            return name

    def downloader(name):
        def download(target, directory, config=None, **kwargs):
            asked.append((name, target, directory, config, kwargs))
            return target

        return download

    blocking = types.ModuleType("stac_asset.blocking")
    for name in ("download_item", "download_item_collection", "download_collection"):
        setattr(blocking, name, downloader(name))
    module = types.ModuleType("stac_asset")
    module.Config = dict
    module.FileNameStrategy = module.ErrorStrategy = _Strategy
    module.blocking = blocking
    monkeypatch.setitem(sys.modules, "stac_asset", module)
    monkeypatch.setitem(sys.modules, "stac_asset.blocking", blocking)
    monkeypatch.setattr(
        sys.modules["pyramids.stac.download"], "import_stac_asset", lambda *_a: None
    )
    return asked


@pytest.mark.parametrize(
    "function", [download_item, download_item_collection, download_collection]
)
class TestDownloads:
    """The three downloaders take `AssetSelection` and `DownloadPolicy`."""

    def test_both_forms_ask_for_the_same_download(self, downloads, function):
        function("T", "out", **SELECTION, **POLICY)
        selection, policy = AssetSelection(**SELECTION), DownloadPolicy(**POLICY)
        function("T", "out", selection=selection, policy=policy)
        separate, grouped = downloads
        assert grouped == separate
        assert separate[3]["include"] == ["B04"]
        assert separate[3]["file_name_strategy"] == "KEY"
        assert separate[4] == {"max_concurrent_downloads": 4}

    def test_the_defaults_ask_for_the_same_download(self, downloads, function):
        function("T", "out")
        function("T", "out", selection=AssetSelection(), policy=DownloadPolicy())
        assert downloads[0] == downloads[1]

    @pytest.mark.parametrize(
        ("group", "separate"),
        [
            ({"selection": AssetSelection()}, {"include": ["B04"]}),
            ({"policy": DownloadPolicy()}, {"s3_requester_pays": True}),
        ],
        ids=["selection", "policy"],
    )
    def test_both_forms_at_once_are_refused(self, downloads, function, group, separate):
        with pytest.raises(ValueError, match="not both"):
            function("T", "out", **group, **separate)
        assert downloads == []


def _raster() -> Dataset:
    """A 2 x 2 raster in EPSG:4326."""
    return Dataset.from_array(
        np.ones((2, 2)), geo_ref=GeoReference(geo=(0, 1, 0, 2, 0, -1), epsg=4326)
    )


def _mesh() -> MeshDataset:
    """One square face in EPSG:4326."""
    return MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2, 3]]),
    )


@pytest.mark.parametrize("build", [_raster, _mesh], ids=["raster", "mesh"])
class TestToStacItem:
    """`to_stac_item` of a raster and of a mesh take `ItemTime` and `ItemAsset`."""

    def test_both_forms_describe_the_same_item(self, build):
        item = build().io.to_stac_item
        separate = item(
            "a",
            asset_href="a.tif",
            asset_key="visual",
            asset_media_type="image/tiff",
            asset_roles=["overview"],
            **TIME,
        )
        asset = ItemAsset(key="visual", media_type="image/tiff", roles=["overview"])
        time = ItemTime(**TIME)
        assert item("a", asset_href="a.tif", time=time, asset=asset) == separate
        assert separate["assets"]["visual"]["roles"] == ["overview"]
        assert separate["properties"]["end_datetime"] == TIME["end_datetime"]

    def test_the_defaults_describe_the_same_item(self, build):
        item = build().io.to_stac_item
        separate = item("a", asset_href="a.tif")
        grouped = item("a", asset_href="a.tif", time=ItemTime(), asset=ItemAsset())
        # Without a moment the item is stamped with the current time.
        for described in (separate, grouped):
            assert described["properties"].pop("datetime")
        assert grouped == separate

    def test_both_forms_at_once_are_refused(self, build):
        item = build().io.to_stac_item
        with pytest.raises(ValueError, match="time= or .* got datetime="):
            item("a", asset_href="a", time=ItemTime(), datetime="2020-01-01T00:00:00Z")
        with pytest.raises(ValueError, match="asset= or .* got asset_key="):
            item("a", asset_href="a", asset=ItemAsset(), asset_key="b")


@pytest.mark.parametrize(
    ("function", "group", "prefix"),
    [
        (search_collections, SearchCriteria, ""),
        *[
            (f, group, "")
            for f in (download_item, download_item_collection, download_collection)
            for group in (AssetSelection, DownloadPolicy)
        ],
        *[
            (f, group, prefix)
            for f in (type(_raster().io).to_stac_item, type(_mesh().io).to_stac_item)
            for group, prefix in ((ItemTime, ""), (ItemAsset, "asset_"))
        ],
    ],
)
def test_the_keyword_defaults_are_the_field_defaults(function, group, prefix):
    """A keyword whose default differed from its field would change what an empty call means."""
    parameters = inspect.signature(function).parameters
    assert {
        field.name: parameters[f"{prefix}{field.name}"].default
        for field in dataclasses.fields(group)
    } == dataclasses.asdict(group())
