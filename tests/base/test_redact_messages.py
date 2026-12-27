"""Redacting a whole message changes the credentials in it and nothing else."""

from __future__ import annotations

import pytest

from pyramids.base.remote import redact_credentials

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
