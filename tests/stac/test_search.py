"""Unit tests for pyramids.stac.search (typed STAC item-search helper, PB-3/M3).

The helper forwards a typed query to ``pystac_client.Client.search`` and returns
the matched ``ItemCollection``. Tests drive a fake client (no network) and cover
kwarg forwarding, the CQL2 conformance gate, shapely->GeoJSON conversion, the
URL-opens-a-client path, and the missing-pystac-client guard.

``item_search`` is the lazy sibling returning the un-executed ``ItemSearch``; its
tests check that the two share one query builder and that ``search`` keeps
returning a materialised ``ItemCollection``.
"""

from __future__ import annotations

import sys
import types

import pytest

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.cli import main
from pyramids.dataset._stac import _check_search_dates
from pyramids.stac.search import item_search, search

pytestmark = pytest.mark.core

# The package exports a `search` function that shadows the `search` submodule
# attribute on `pyramids.stac`, so attribute-based lookups resolve to the
# function. Fetch the real module object from sys.modules to monkeypatch its
# globals (import_pystac_client / open_client).
_SEARCH_MOD = sys.modules["pyramids.stac.search"]


class _FakeSearch:
    """Stand-in for pystac_client.ItemSearch."""

    def __init__(self, kwargs):
        self.kwargs = kwargs

    def item_collection(self):
        """Return a sentinel standing in for the matched ItemCollection."""
        return ("ITEMS", self.kwargs)

    def matched(self):
        """Return a stand-in total hit count."""
        return 7

    def items(self):
        """Yield stand-in items one by one."""
        yield "ITEM-0"
        yield "ITEM-1"


class _FakeSession:
    """Stand-in for the ``requests.Session`` a Client's ``StacApiIO`` holds.

    Modelled on the real attribute chain (``client._stac_io.session``) rather
    than on a ``Client.close()`` that pystac-client does not define.
    """

    def __init__(self):
        self.closed = False

    def close(self):
        """Record that the session was released."""
        self.closed = True


class _FakeClient:
    """Stand-in for pystac_client.Client recording the search kwargs."""

    def __init__(self, conforms=True):
        self._conforms = conforms
        self.search_kwargs = None
        self.session = _FakeSession()
        self._stac_io = types.SimpleNamespace(session=self.session)

    def conforms_to(self, _conformance_class):
        """Report whether the (fake) endpoint advertises the class."""
        return self._conforms

    def search(self, **kwargs):
        """Record kwargs and return a fake search whose item_collection echoes them."""
        self.search_kwargs = kwargs
        return _FakeSearch(kwargs)


@pytest.fixture(autouse=True)
def _stub_pystac_client(request, monkeypatch):
    """Stub the pystac-client import + ConformanceClasses so no extra is needed.

    `search` calls `import_pystac_client` then `from pystac_client import
    ConformanceClasses`. We satisfy the guard and inject a tiny module exposing
    a `ConformanceClasses.FILTER` attribute so the test runs without the extra.

    Tests marked `stac` want the real package, so the stub steps aside for them.
    """
    if request.node.get_closest_marker("stac") is None:
        monkeypatch.setattr(_SEARCH_MOD, "import_pystac_client", lambda *a, **k: None)
        fake_mod = types.ModuleType("pystac_client")
        fake_mod.ConformanceClasses = types.SimpleNamespace(FILTER="filter")
        monkeypatch.setitem(sys.modules, "pystac_client", fake_mod)


class TestSearch:
    """Tests for the search() helper."""

    def test_forwards_query_kwargs(self):
        """All typed kwargs reach client.search unchanged.

        Test scenario:
            collections/bbox/datetime/query/max_items/limit are forwarded
            verbatim and the matched ItemCollection is returned.
        """
        client = _FakeClient()
        result, kwargs = search(
            client,
            "sentinel-2-l2a",
            bbox=(11.0, 46.0, 11.2, 46.2),
            datetime="2023-06/2023-08",
            query={"eo:cloud_cover": {"lt": 20}},
            max_items=10,
            limit=5,
        )
        assert result == "ITEMS", (
            f"should return the item_collection sentinel, got {result}"
        )
        assert kwargs["collections"] == "sentinel-2-l2a", (
            f"collections not forwarded: {kwargs}"
        )
        assert kwargs["bbox"] == (
            11.0,
            46.0,
            11.2,
            46.2,
        ), f"bbox not forwarded: {kwargs}"
        assert kwargs["datetime"] == "2023-06/2023-08", (
            f"datetime not forwarded: {kwargs}"
        )
        assert kwargs["max_items"] == 10, f"max_items not forwarded: {kwargs}"
        assert kwargs["limit"] == 5, f"limit not forwarded: {kwargs}"

    def test_bbox_and_intersects_mutually_exclusive(self):
        """L2: passing both bbox and intersects raises before any client call.

        Test scenario:
            The STAC API forbids both; the helper rejects it early with a clear
            message (no client needed).
        """
        client = _FakeClient()
        with pytest.raises(ValueError, match="mutually exclusive"):
            search(
                client,
                "c",
                bbox=(0, 0, 1, 1),
                intersects={"type": "Point", "coordinates": [0, 0]},
            )

    def test_filter_requires_conformance(self):
        """A CQL2 filter against a non-conforming endpoint raises ValueError.

        Test scenario:
            conforms_to(FILTER) is False -> clear error before any search.
        """
        client = _FakeClient(conforms=False)
        with pytest.raises(ValueError, match="FILTER conformance"):
            search(client, "c", filter={"op": "=", "args": [{"property": "x"}, 1]})

    def test_filter_passes_when_conforming(self):
        """A filter is forwarded when the endpoint advertises FILTER.

        Test scenario:
            conforms_to True -> the filter reaches client.search.
        """
        client = _FakeClient(conforms=True)
        flt = {"op": "<=", "args": [{"property": "eo:cloud_cover"}, 20]}
        _, kwargs = search(client, "c", filter=flt)
        assert kwargs["filter"] == flt, f"filter not forwarded: {kwargs}"

    def test_intersects_shapely_converted_to_geojson(self):
        """A shapely-like geometry is converted to a GeoJSON dict.

        Test scenario:
            An object exposing __geo_interface__ is replaced by that mapping
            before the request.
        """

        class _Geom:
            __geo_interface__ = {"type": "Point", "coordinates": [11.0, 46.0]}

        client = _FakeClient()
        _, kwargs = search(client, "c", intersects=_Geom())
        assert kwargs["intersects"] == {
            "type": "Point",
            "coordinates": [11.0, 46.0],
        }, f"shapely geom should convert to GeoJSON, got {kwargs['intersects']}"

    def test_intersects_geojson_dict_passthrough(self):
        """A GeoJSON dict is forwarded unchanged.

        Test scenario:
            A plain dict (no __geo_interface__) reaches client.search as-is.
        """
        geom = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
        client = _FakeClient()
        _, kwargs = search(client, "c", intersects=geom)
        assert kwargs["intersects"] == geom, (
            f"GeoJSON dict should pass through: {kwargs['intersects']}"
        )

    def test_url_opens_client(self, monkeypatch):
        """A URL argument is opened into a client via open_client.

        Test scenario:
            search(url, ...) calls open_client(url, signer=...) and searches the
            resulting client.
        """
        opened = {}
        client = _FakeClient()

        def fake_open_client(url, *, signer=None):
            opened["url"] = url
            opened["signer"] = signer
            return client

        monkeypatch.setattr(_SEARCH_MOD, "open_client", fake_open_client)
        result, _ = search("https://example.com/v1", "c", signer="SIGNER")
        assert opened["url"] == "https://example.com/v1", f"URL not opened: {opened}"
        assert opened["signer"] == "SIGNER", (
            f"signer not forwarded to open_client: {opened}"
        )
        assert result == "ITEMS", "should return the searched client's items"

    def test_forwards_ids(self):
        """STAC-14: `ids` reaches client.search unchanged.

        Test scenario:
            A sequence of item ids is forwarded verbatim so the API fetches
            those items directly.
        """
        client = _FakeClient()
        _, kwargs = search(client, "c", ids=["a", "b"])
        assert kwargs["ids"] == ["a", "b"], f"ids not forwarded: {kwargs}"

    def test_forwards_fields(self):
        """STAC-14: an include/exclude `fields` selection reaches client.search.

        Test scenario:
            The fields-extension dict is forwarded verbatim.
        """
        client = _FakeClient()
        selection = {"include": ["id"], "exclude": ["geometry"]}
        _, kwargs = search(client, "c", fields=selection)
        assert kwargs["fields"] == selection, f"fields not forwarded: {kwargs}"

    def test_ids_and_fields_default_to_none(self):
        """Omitting the new kwargs forwards None, leaving the query unchanged.

        Test scenario:
            A call written before STAC-14 produces the same request as before,
            with `ids`/`fields` explicitly unset.
        """
        client = _FakeClient()
        search(client, "c")
        assert client.search_kwargs["ids"] is None, (
            f"ids should default to None: {client.search_kwargs}"
        )
        assert client.search_kwargs["fields"] is None, (
            f"fields should default to None: {client.search_kwargs}"
        )

    def test_an_error_while_reading_the_results_is_left_alone(self):
        """Reading the items sends requests, so its errors are not about the query."""
        client = _FakeClient()
        error = Exception("connection lost")

        def lose_connection():
            raise error

        client.search = lambda **kwargs: types.SimpleNamespace(
            item_collection=lose_connection
        )
        with pytest.raises(Exception) as caught:
            search(client, "c")
        assert caught.value is error


class TestItemSearch:
    """Tests for item_search(), the lazy counterpart exposing paging."""

    def test_returns_the_search_object(self):
        """item_search returns the ItemSearch itself, not an ItemCollection.

        Test scenario:
            The returned object exposes matched()/items()/pages-style access
            rather than the materialised item collection.
        """
        client = _FakeClient()
        result = item_search(client, "c")
        assert result.matched() == 7, (
            f"should expose the server hit count, got {result.matched()}"
        )
        assert list(result.items()) == ["ITEM-0", "ITEM-1"], (
            "should expose the item iterator"
        )

    def test_search_materialises_what_item_search_defers(self):
        """search() is item_search() plus item_collection(), same query.

        Test scenario:
            Both entry points build identical kwargs; only search() calls
            item_collection() on the result (backward-compatible default).
        """
        lazy_client = _FakeClient()
        eager_client = _FakeClient()
        deferred = item_search(lazy_client, "c", bbox=(0, 0, 1, 1), limit=3)
        eager, _ = search(eager_client, "c", bbox=(0, 0, 1, 1), limit=3)
        assert lazy_client.search_kwargs == eager_client.search_kwargs, (
            "both entry points should build the same query"
        )
        assert eager == "ITEMS", f"search should materialise the items, got {eager}"
        assert deferred.item_collection() == ("ITEMS", deferred.kwargs), (
            "the deferred search should still materialise on demand"
        )

    def test_shares_the_guards_with_search(self):
        """item_search keeps the bbox/intersects and FILTER guards.

        Test scenario:
            Both guards fire from the lazy entry point too, before any request.
        """
        both_geometries_client = _FakeClient()
        with pytest.raises(ValueError, match="mutually exclusive"):
            item_search(
                both_geometries_client,
                "c",
                bbox=(0, 0, 1, 1),
                intersects={"type": "Point", "coordinates": [0, 0]},
            )
        non_conforming_client = _FakeClient(conforms=False)
        with pytest.raises(ValueError, match="FILTER conformance"):
            item_search(non_conforming_client, "c", filter={"op": "isNull"})


class TestClientLifetime:
    """`search` releases a client it opened; `item_search` cannot, and says so.

    Test scenario:
        ``Client.open`` keeps a ``requests.Session`` on the returned object. The
        eager entry point materialises everything before returning, so the
        session it minted has no further use and is closed. The lazy one hands
        back an ``ItemSearch`` that will keep issuing requests through exactly
        that session, so closing it would break the object — it stays open on
        the success path and is released only when the query is rejected.
    """

    def test_search_closes_the_client_it_opened(self, monkeypatch):
        """A URL call to search releases the session once the items are in."""
        client = _FakeClient()
        monkeypatch.setattr(
            _SEARCH_MOD, "open_client", lambda url, *, signer=None: client
        )
        search("https://example.com/v1", "c")
        assert client.session.closed, "search leaked its client session"

    def test_search_closes_the_client_when_the_gate_rejects(self, monkeypatch):
        """A refused filter still releases the session search opened."""
        client = _FakeClient(conforms=False)
        monkeypatch.setattr(
            _SEARCH_MOD, "open_client", lambda url, *, signer=None: client
        )
        with pytest.raises(ValueError, match="FILTER conformance"):
            search("https://example.com/v1", "c", filter={"op": "isNull"})
        assert client.session.closed, "the rejected search leaked its client session"

    def test_search_leaves_a_caller_supplied_client_open(self):
        """A client passed in is not closed — the caller still owns it."""
        client = _FakeClient()
        search(client, "c")
        assert not client.session.closed, "a caller's client must not be closed"

    def test_item_search_keeps_the_client_it_opened_open(self, monkeypatch):
        """The lazy search still needs its session, so it is not closed.

        Test scenario:
            ``.matched()`` / ``.items()`` / ``.pages()`` all issue further
            requests through the client, so releasing it here would break the
            returned object rather than fix a leak.
        """
        client = _FakeClient()
        monkeypatch.setattr(
            _SEARCH_MOD, "open_client", lambda url, *, signer=None: client
        )
        item_search("https://example.com/v1", "c")
        assert not client.session.closed, (
            "item_search must leave the session its result reads through open"
        )

    def test_item_search_closes_the_client_when_the_gate_rejects(self, monkeypatch):
        """Nothing is returned on the error path, so the session is released."""
        client = _FakeClient(conforms=False)
        monkeypatch.setattr(
            _SEARCH_MOD, "open_client", lambda url, *, signer=None: client
        )
        with pytest.raises(ValueError, match="FILTER conformance"):
            item_search("https://example.com/v1", "c", filter={"op": "isNull"})
        assert client.session.closed, "the rejected item_search leaked its session"


class _RefusingClient(_FakeClient):
    """A client whose `search` raises the given error instead of building a query."""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def search(self, **kwargs):
        """Raise the error the client was built with."""
        raise self.error


class _ServerError(Exception):
    """A subclass of `Exception`, as `pystac_client.exceptions.APIError` is."""


@pytest.mark.parametrize("function", [search, item_search])
class TestRefusedQuery:
    """What a plain `Exception` and every other error become (#2097)."""

    def test_plain_exception_becomes_a_value_error(self, function):
        """The message and the original error are both kept.

        Args:
            function: The entry point under test.
        """
        original = Exception("invalid datetime component: yesterday")
        client = _RefusingClient(original)
        with pytest.raises(ValueError) as caught:
            function(client, "c", datetime="yesterday")
        assert str(caught.value) == (
            "Invalid STAC query: invalid datetime component: yesterday"
        )
        assert caught.value.__cause__ is original

    @pytest.mark.parametrize(
        "error", [_ServerError("503"), KeyError("search"), TypeError("bbox")]
    )
    def test_any_other_error_is_left_alone(self, function, error):
        """Only the exact type `Exception` is converted.

        Args:
            function: The entry point under test.
            error: What the client raises.
        """
        client = _RefusingClient(error)
        with pytest.raises(type(error)) as caught:
            function(client, "c")
        assert caught.value is error

    def test_the_client_it_opened_is_closed(self, function, monkeypatch):
        """A refused query returns nothing, so the session is released.

        Args:
            function: The entry point under test.
            monkeypatch: pytest monkeypatch fixture.
        """
        client = _RefusingClient(Exception("Invalid limit of 0"))
        monkeypatch.setattr(
            _SEARCH_MOD, "open_client", lambda url, *, signer=None: client
        )
        with pytest.raises(ValueError, match="Invalid limit of 0"):
            function("https://example.com/v1", "c", limit=0)
        assert client.session.closed, "the refused query leaked its session"


@pytest.fixture
def offline_catalog(monkeypatch):
    """A real `pystac_client.Client` built from a dict, used for every URL.

    It has no `root` link, because the client would open that. Its search endpoint does
    not exist, so these tests can only build a query, never send one.

    Args:
        monkeypatch: pytest monkeypatch fixture.

    Returns:
        pystac_client.Client: The client.
    """
    from pystac_client import Client

    client = Client.from_dict(
        {
            "type": "Catalog",
            "id": "offline",
            "stac_version": "1.0.0",
            "description": "offline",
            "conformsTo": [
                "https://api.stacspec.org/v1.0.0/core",
                "https://api.stacspec.org/v1.0.0/item-search",
            ],
            "links": [
                {
                    "rel": "search",
                    "href": "https://stac.invalid/search",
                    "type": "application/geo+json",
                    "method": "POST",
                },
            ],
        }
    )
    monkeypatch.setattr(_SEARCH_MOD, "open_client", lambda url, *, signer=None: client)
    return client


@pytest.mark.stac
class TestMalformedQueryWithTheRealClient:
    """`pystac-client` itself refuses these before it sends anything (#2097)."""

    @pytest.mark.parametrize("function", [search, item_search])
    @pytest.mark.parametrize(
        "criteria, message",
        [
            ({"datetime": "yesterday"}, "invalid datetime component: yesterday"),
            ({"datetime": "2021/06/01/2021-06-10"}, "too many datetime components"),
            ({"limit": 0}, "Invalid limit of 0"),
            ({"limit": 10001}, "Invalid limit of 10001"),
            ({"query": 5}, "Unsupported query format"),
        ],
    )
    def test_raises_a_value_error(self, offline_catalog, function, criteria, message):
        """Each malformed argument is a `ValueError` that says what is wrong.

        Args:
            offline_catalog: The client the query is built with.
            function: The entry point under test.
            criteria: The malformed keyword.
            message: Part of what `pystac-client` says about it.
        """
        with pytest.raises(ValueError, match=f"^Invalid STAC query: {message}"):
            function(offline_catalog, "c", **criteria)

    @pytest.mark.parametrize(
        "argv, message",
        [
            (
                ["stac", "search", "URL", "--collections", "c", "--datetime", "soon"],
                "Invalid STAC query: invalid datetime component: soon",
            ),
            (
                ["stac", "download", "URL", "--collections", "c", "--datetime", "soon"]
                + ["--out", "OUT"],
                "Invalid STAC query: invalid datetime component: soon",
            ),
            (
                ["collection", "import", "point", "OUT/cube.nc", "--stac", "URL"]
                + ["--lat", "46", "--lon", "11", "--collection", "c", "--bands", "B04"]
                + ["--edge-size", "8", "--resolution", "10"]
                + ["--start", "2021/06/01", "--end", "2021-06-10"],
                "start_date must be YYYY-MM-DD or an RFC 3339 timestamp, "
                "got '2021/06/01'",
            ),
        ],
        ids=["stac search", "stac download", "collection import point"],
    )
    def test_the_cli_reports_a_mistake_not_a_bug(
        self, offline_catalog, tmp_path, capsys, argv, message
    ):
        """The commands print the reason, without `unexpected failure`.

        Args:
            offline_catalog: The client every URL opens.
            tmp_path: Where the commands may write.
            capsys: Captures the error line.
            argv: The command, with `URL` and `OUT` to fill in.
            message: The whole error after `error: `.
        """
        argv = [
            word.replace("URL", "https://stac.invalid").replace("OUT", str(tmp_path))
            for word in argv
        ]
        assert main(argv) == 1
        assert capsys.readouterr().err.strip() == f"error: {message}"

    @pytest.mark.parametrize(
        "date",
        ["2021", "2021-06", "2021-06-01", "", ".."]
        + ["2021-06-01T00:00:00", "2021-06-01t00:00:00z", "2021-06-01T00:00:00.5Z"]
        + ["2021-06-01T00:00:00+02:00", "2021-06-01T00:00:00.123456-05:30"],
    )
    def test_from_point_allows_every_date_the_client_reads(self, offline_catalog, date):
        """The check `from_point` does first is never stricter than `pystac-client`.

        Args:
            offline_catalog: The client the query is built with.
            date: A date the client accepts as one end of a range.
        """
        item_search(offline_catalog, "c", datetime=f"{date}/{date}")
        _check_search_dates(start_date=date, end_date=date)


class TestSearchMissingDependency:
    """The missing-pystac-client guard fires before any client access."""

    def test_raises_optional_package_error(self, monkeypatch):
        """search raises OptionalPackageDoesNotExist when the extra is absent.

        Test scenario:
            import_pystac_client raises -> the error points at the [stac] extra.
        """

        def _raise(*_a, **_k):
            raise OptionalPackageDoesNotExist("search requires 'pystac-client'")

        monkeypatch.setattr(_SEARCH_MOD, "import_pystac_client", _raise)
        with pytest.raises(OptionalPackageDoesNotExist, match="pystac-client"):
            search("https://example.com/v1", "c")
