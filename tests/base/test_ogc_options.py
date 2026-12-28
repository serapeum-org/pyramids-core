"""The option objects of the OGC readers: each takes the place of the argument that leads its group."""

from __future__ import annotations

import inspect

import pytest

from pyramids.base import _ogc_options
from pyramids.dataset import Dataset, _ogc_coverages, _wcs, _wms
from pyramids.feature import FeatureCollection, _oapif, _wfs
from pyramids.ogc import OgcService

pytestmark = pytest.mark.core

BBOX = (2.0, 48.0, 6.0, 51.0)
AUTH = ("user", "secret")

#: Every reader, and the arguments it needs besides the endpoint.
READERS = {
    Dataset.from_wcs: {"coverage": "c", "bbox": BBOX},
    Dataset.from_ogc_coverages: {"coverage": "c", "bbox": BBOX},
    Dataset.from_wms: {"layers": "c", "bbox": BBOX, "size": (4, 3)},
    Dataset.from_wmts: {"layer": "c", "bbox": BBOX},
    FeatureCollection.from_wfs: {"typename": "c"},
    FeatureCollection.from_ogc_features: {"collection": "c"},
}


def _id(value) -> str | None:
    """Name a reader in a test id."""
    return getattr(value, "__name__", None)


class _Reached(Exception):
    """Raised in place of the first request, with what it would have been sent."""


@pytest.fixture
def first_request(monkeypatch):
    """Stop each reader at its first request and return the service it was about to ask."""

    def discovery(endpoint, *rest):
        *_, auth, timeout = rest
        raise _Reached(endpoint, auth, timeout)

    def opened(connection, *_rest):
        raise _Reached(connection, *configured)

    configured: list = []

    def config(auth, timeout):
        configured[:] = [auth, timeout]
        return {}

    monkeypatch.setattr(_wcs, "_get_capabilities", discovery)
    monkeypatch.setattr(_wfs, "_get_capabilities", discovery)
    monkeypatch.setattr(_ogc_coverages, "_get_collections", discovery)
    monkeypatch.setattr(_oapif, "_get_collections", discovery)
    monkeypatch.setattr(_wms, "_gdal_http_config", config)
    monkeypatch.setattr(_wms, "_open", opened)

    def run(reader, *args, **kwargs):
        with pytest.raises(_Reached) as reached:
            reader(*args, **kwargs)
        return reached.value.args

    return run


@pytest.mark.parametrize(("reader", "own"), READERS.items(), ids=_id)
class TestOgcService:
    """`endpoint` takes a URL, or an `OgcService` with the credentials and the timeout."""

    def test_both_forms_send_the_same_request(self, first_request, reader, own):
        url = "https://h/ogc"
        separate = first_request(reader, url, auth=AUTH, timeout=5.0, **own)
        service = OgcService(url, auth=AUTH, timeout=5.0)
        assert first_request(reader, service, **own) == separate
        assert separate[1:] == (AUTH, 5.0)
        assert "https://h/ogc" in separate[0]

    def test_the_defaults_send_the_same_request(self, first_request, reader, own):
        separate = first_request(reader, "https://h/ogc", **own)
        assert first_request(reader, OgcService("https://h/ogc"), **own) == separate
        assert separate[1:] == (None, 60.0)

    @pytest.mark.parametrize("extra", [{"auth": AUTH}, {"timeout": 5.0}], ids=str)
    def test_both_forms_at_once_are_refused(self, reader, own, extra):
        with pytest.raises(ValueError, match=f"not both; got {next(iter(extra))}="):
            reader(OgcService("https://h/ogc"), **own, **extra)

    def test_the_keyword_defaults_are_the_field_defaults(self, reader, own):
        parameters = inspect.signature(reader).parameters
        service = OgcService("https://h")
        assert parameters["auth"].default == service.auth
        assert parameters["timeout"].default == service.timeout


def test_the_password_is_not_printed():
    """Credentials stay out of the `repr`, which ends up in logs and tracebacks."""
    service = OgcService("https://h/ogc", auth=AUTH)
    assert "secret" not in repr(service)
    assert "user" not in repr(service)
    assert service.auth == AUTH


def test_the_public_module_offers_the_same_class():
    """`pyramids.ogc` re-exports the class that the readers check for."""
    assert OgcService is _ogc_options.OgcService
