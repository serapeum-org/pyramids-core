"""Redacting a whole message changes the credentials in it and nothing else."""

from __future__ import annotations

import pytest

from pyramids.base.remote import redact_credentials
from pyramids.stac._vrt import _embed_source_options

pytestmark = pytest.mark.core

_URL = "https://h/a.tif"


class TestVersionIdIsDroppedAlone:
    """Removing a `versionId` leaves the text around it."""

    @pytest.mark.parametrize(
        "text, expected",
        [
            (
                f"could not open '{_URL}?versionId=3HL.k_t-J': HTTP response code: 404",
                f"could not open '{_URL}': HTTP response code: 404",
            ),
            (f"{_URL}?versionId=v1. Skipping it", f"{_URL}. Skipping it"),
            (f"{_URL}?versionId=3sL4kq+rmSpX/d3dIb=: 404", f"{_URL}: 404"),
            (f"({_URL}?versionId=v1), b.tif", f"({_URL}), b.tif"),
            (
                f"Files: {_URL}?versionId=v1\nSize is 4, 4",
                f"Files: {_URL}\nSize is 4, 4",
            ),
            (f"{_URL}?versionId=v1&a=1 then text", f"{_URL}?a=1 then text"),
            (f"{_URL}?a=1&versionId=v1&b=2 then text", f"{_URL}?a=1&b=2 then text"),
            (f"{_URL}?a=1&version_id=v1 then text", f"{_URL}?a=1 then text"),
            (f"{_URL}?versionId=a&versionId=b then text", f"{_URL} then text"),
        ],
    )
    def test_the_rest_of_the_message_survives(self, text, expected):
        assert redact_credentials(text) == expected

    def test_subdatasets_of_a_versioned_file_stay_distinct(self):
        names = [
            f'NETCDF:"/vsicurl/{_URL}?versionId=v1":{v}' for v in ("temp", "precip")
        ]
        assert [redact_credentials(name) for name in names] == [
            f'NETCDF:"/vsicurl/{_URL}":temp',
            f'NETCDF:"/vsicurl/{_URL}":precip',
        ]

    @pytest.mark.parametrize("text", ["Did you mean 'nearest'?", "a & b &", "why?\n"])
    def test_ordinary_punctuation_is_untouched(self, text):
        assert redact_credentials(text) == text


@pytest.mark.parametrize(
    "query, hidden",
    [
        (
            "X-Amz-Credential=AKIAEXAMPLE%2F20261226%2Fus-east-1&X-Amz-Signature=5f2b",
            "AKIAEXAMPLE",
        ),
        ("AWSAccessKeyId=AKIAEXAMPLE&Expires=1&Signature=5f2b", "AKIAEXAMPLE"),
        ("X-Goog-Credential=me%40proj.iam&X-Goog-Signature=5f2b", "me%40proj"),
        ("GoogleAccessId=me@proj.iam&Expires=1&Signature=5f2b", "me@proj"),
        ("AccessKey=AKIAEXAMPLE&Signature=5f2b", "AKIAEXAMPLE"),
    ],
    ids=["s3-v4", "s3-v2", "gcs-v4", "gcs-v2", "access-key"],
)
def test_a_presigned_url_hides_who_signed_it(query, hidden):
    redacted = redact_credentials(f"{_URL}?{query}")
    assert hidden not in redacted
    assert "5f2b" not in redacted


@pytest.mark.parametrize(
    "query",
    [
        "sig=TOKEN",
        "sv=2021&sig=TOKEN&se=2026",
        "X-Amz-Credential=TOKEN%2F2026&X-Amz-Signature=TOKEN",
        "sig=a%2BTOKEN%2F",
    ],
)
def test_a_signed_url_inside_a_source_path_is_masked(query):
    """A mosaic holds each source as a `/vsicurl?` path with the URL percent-encoded in it."""
    source = _embed_source_options(f"{_URL}?{query}", None)
    assert "TOKEN" in source, (
        "the path no longer holds the token, so this test proves nothing"
    )
    message = redact_credentials(f"Can't open {source}. Skipping it")
    assert "TOKEN" not in message
    assert message.endswith("Skipping it")
    assert "a.tif" in message


def test_the_options_after_an_encoded_credential_survive():
    text = (
        "/vsicurl?url=https%3A%2F%2Fh%2Fa.tif%3Fsig%3DTOKEN%26sv%3D2021&empty_dir=yes"
    )
    assert redact_credentials(text) == text.replace("TOKEN", "<redacted>")
