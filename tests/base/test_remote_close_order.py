"""`CloudConfig` blocks that are closed in any order."""

import itertools

import pytest
from osgeo import gdal

from pyramids.base.remote import CloudConfig

pytestmark = pytest.mark.core
KEYS = ("AWS_S3_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")


def _block(name):
    return CloudConfig(extra={key: f"{name}-{key}" for key in KEYS})


def _seen():
    return [gdal.GetThreadLocalConfigOption(key) for key in KEYS]


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_the_last_open_block_wins_and_nothing_stays(order):
    """Three blocks closed in any order leave the newest open one in force, then nothing."""
    blocks = [_block(name) for name in "abc"]
    for block in blocks:
        block.__enter__()
    still_open = [0, 1, 2]
    for index in order:
        blocks[index].__exit__(None, None, None)
        still_open.remove(index)
        expected = (
            [f"{'abc'[max(still_open)]}-{key}" for key in KEYS]
            if still_open
            else [None] * 3
        )
        assert _seen() == expected


def test_a_plain_gdal_block_in_between_is_restored():
    """A `gdal.config_options` block between two of ours gets its value back."""
    with CloudConfig(extra={"AWS_REGION": "a"}):
        with gdal.config_options({"AWS_REGION": "b"}):
            with CloudConfig(extra={"AWS_REGION": "c"}):
                pass
            assert gdal.GetThreadLocalConfigOption("AWS_REGION") == "b"
        assert gdal.GetThreadLocalConfigOption("AWS_REGION") == "a"
    assert gdal.GetThreadLocalConfigOption("AWS_REGION") is None
