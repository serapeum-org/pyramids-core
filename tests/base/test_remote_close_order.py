"""`CloudConfig` blocks that are closed in any order."""

import itertools

import pytest
from osgeo import gdal

from pyramids.base.remote import (
    CloudConfig,
    _close_layer,
    _open_layer,
    _pop_path_option,
    _push_path_option,
)

pytestmark = pytest.mark.core
KEYS = ("AWS_S3_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")


BUCKET = "/vsis3/a-bucket/"


@pytest.mark.parametrize("path", [None, BUCKET + "x.tif"], ids=["thread", "bucket"])
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_the_last_open_block_wins_and_nothing_stays(order, path):
    """Three blocks closed in any order leave the newest open one in force, then nothing.

    Args:
        order: The order in which the blocks close.
        path: `None` sets the options for the thread, a path sets them for its bucket.
    """
    blocks = [
        CloudConfig(extra={key: f"{name}-{key}" for key in KEYS}, path=path)
        for name in "abc"
    ]
    for block in blocks:
        block.__enter__()
    still_open = [0, 1, 2]
    for index in order:
        blocks[index].__exit__(None, None, None)
        still_open.remove(index)
        newest = "abc"[max(still_open)] if still_open else None
        in_force = [
            gdal.GetThreadLocalConfigOption(key)
            if path is None
            else gdal.GetPathSpecificOption(path, key)
            for key in KEYS
        ]
        assert in_force == [newest and f"{newest}-{key}" for key in KEYS]


def test_a_plain_gdal_block_in_between_is_restored():
    """A `gdal.config_options` block between two of ours gets its value back."""
    with CloudConfig(extra={"AWS_REGION": "a"}):
        with gdal.config_options({"AWS_REGION": "b"}):
            with CloudConfig(extra={"AWS_REGION": "c"}):
                pass
            assert gdal.GetThreadLocalConfigOption("AWS_REGION") == "b"
        assert gdal.GetThreadLocalConfigOption("AWS_REGION") == "a"
    assert gdal.GetThreadLocalConfigOption("AWS_REGION") is None


def test_closing_twice_changes_nothing():
    """A finalizer can close a block that was closed already, while a newer one is open."""
    first = _open_layer({"AWS_REGION": "a"})
    _close_layer(first)
    with CloudConfig(extra={"AWS_REGION": "b"}):
        _close_layer(first)
        assert gdal.GetThreadLocalConfigOption("AWS_REGION") == "b"
    assert gdal.GetThreadLocalConfigOption("AWS_REGION") is None


def test_the_cache_size_is_refused_and_leaves_nothing_behind():
    """`GDAL_CACHEMAX` belongs to the whole process, so a block of one thread cannot set it."""
    config = CloudConfig(extra={"AWS_REGION": "a", "GDAL_CACHEMAX": "64"})
    with pytest.raises(ValueError, match="GDAL_CACHEMAX applies to the whole process"):
        config.__enter__()
    assert gdal.GetThreadLocalConfigOption("AWS_REGION") is None


def test_blocks_with_equal_bucket_options_are_told_apart():
    """The option stays until the last of two equal blocks is closed, whichever closes first."""
    first, second = (
        CloudConfig(extra={"AWS_REGION": "a"}, path=BUCKET + "x.tif") for _ in range(2)
    )
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert gdal.GetPathSpecificOption(BUCKET, "AWS_REGION") == "a"
    second.__exit__(None, None, None)
    assert gdal.GetPathSpecificOption(BUCKET, "AWS_REGION") is None


def test_taking_back_a_bucket_option_twice_changes_nothing():
    """An option that is gone already is not looked for in the values of another block."""
    pushed = []
    _push_path_option(BUCKET, {"AWS_REGION": "a"}, pushed)
    _pop_path_option(*pushed[0])
    with CloudConfig(extra={"AWS_REGION": "a"}, path=BUCKET + "x.tif"):
        _pop_path_option(*pushed[0])
        assert gdal.GetPathSpecificOption(BUCKET, "AWS_REGION") == "a"
