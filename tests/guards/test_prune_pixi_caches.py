"""Guard the cache pruner that keeps `srcbuild-*` from being evicted.

GitHub caps a repository at 10 GB of Actions cache and evicts least-recently-used entries
past that. The shared `python-setup/pixi` action mints a new ~300-500 MiB entry per
platform on every `pixi.lock` change and never removes the superseded one, so those
entries -- touched by every `tests.yml` run -- crowd out `srcbuild-distfiles-*` and
`srcbuild-glibc-*`, which are the expensive ones to rebuild and the ones that stop a
transient upstream 5xx from failing a release wheel build (#1781).

The selection is what matters here, not the HTTP: deleting a cache is irreversible, and
deleting the wrong one costs a cold build at best and a broken release leg at worst. These
pin the two properties that make it safe -- a family is never emptied, and nothing outside
the prefix is ever considered -- plus the grouping that decides what a family is.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "ci" / "prune-pixi-caches.py"


def _load():
    """Import the hyphenated CLI script by path, as the other ci/ guards do."""
    spec = importlib.util.spec_from_file_location("prune_pixi_caches", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_pruner = _load()


def _cache(
    key: str, accessed: str, ref: str = "refs/heads/main", size: int = 1
) -> dict:
    """Build one cache record in the shape the REST API returns."""
    return {
        "id": abs(hash((key, ref))) % 100000,
        "key": key,
        "ref": ref,
        "last_accessed_at": accessed,
        "size_in_bytes": size,
    }


class TestTheFamilyGroupingMatchesTheActionsKeyShape:
    """`pixi-<env>-<platform>-<lock>` must group by env+platform, not by lock."""

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("pixi-abc-linux-64-def", "pixi-abc-linux-64"),
            ("pixi-abc-osx-arm64-def", "pixi-abc-osx-arm64"),
            ("pixi-abc-win-64-def", "pixi-abc-win-64"),
        ],
        ids=["linux", "osx-arm64", "win"],
    )
    def test_the_lock_hash_is_dropped_and_the_platform_kept(
        self, key: str, expected: str
    ):
        """The per-lock suffix goes; the platform stays, so platforms never merge."""
        assert _pruner.cache_family(key) == expected

    def test_a_key_with_no_dash_is_its_own_family(self):
        """An unrecognised key shape must not collapse into a shared family.

        Test scenario:
            The key is owned by the shared `python-setup/pixi` action, not by this repo,
            so it can change without warning. If it stops matching the dash shape, every
            key becomes its own family and `keep >= 1` leaves all of them alone -- the
            pruner does nothing rather than deleting across platforms.
        """
        assert _pruner.cache_family("pixi") == "pixi"


class TestNothingLiveIsEverDeleted:
    """The irreversible half: what the pruner must never select."""

    def test_the_newest_of_each_family_survives(self):
        """With keep=2, the two most recently accessed of a family are retained."""
        caches = [
            _cache("pixi-a-linux-64-old", "2026-12-01T00:00:00Z"),
            _cache("pixi-a-linux-64-mid", "2026-12-05T00:00:00Z"),
            _cache("pixi-a-linux-64-new", "2026-12-08T00:00:00Z"),
        ]
        stale = _pruner.select_stale(caches, keep=2)
        assert [c["key"] for c in stale] == ["pixi-a-linux-64-old"]

    def test_a_family_smaller_than_keep_is_untouched(self):
        """A platform with only one entry is never pruned to nothing."""
        caches = [_cache("pixi-a-win-64-only", "2026-12-01T00:00:00Z")]
        assert _pruner.select_stale(caches, keep=2) == []

    def test_keep_below_one_is_refused(self):
        """`keep=0` would delete a live cache, so it raises rather than running."""
        with pytest.raises(ValueError, match="never emptied"):
            _pruner.select_stale([], keep=0)

    def test_a_cache_outside_the_prefix_is_never_selected(self):
        """`srcbuild-*` is the whole point: it must be invisible to the pruner.

        Test scenario:
            The pruner exists to protect these entries. Were the prefix filter to slip,
            it would delete the very caches it is meant to preserve -- and they are the
            ones a release leg cannot cheaply rebuild.
        """
        caches = [
            _cache("srcbuild-distfiles-aaa", "2026-12-01T00:00:00Z"),
            _cache("srcbuild-glibc-x86_64-bbb", "2026-12-01T00:00:00Z"),
            _cache("pre-commit-ccc", "2026-12-01T00:00:00Z"),
        ]
        assert _pruner.select_stale(caches, keep=1) == []

    def test_each_ref_is_pruned_independently(self):
        """A pull request's cache never counts against main's budget, or vice versa."""
        caches = [
            _cache("pixi-a-linux-64-x", "2026-12-01T00:00:00Z", ref="refs/heads/main"),
            _cache(
                "pixi-a-linux-64-y", "2026-12-02T00:00:00Z", ref="refs/pull/9/merge"
            ),
        ]
        assert _pruner.select_stale(caches, keep=1) == []
