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
import json
import subprocess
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
    """`pixi-<env><platform>-<lock>` must group by env+platform, not by lock.

    The keys below are real shapes abbreviated, not invented ones: the action emits no
    separator between the env hash and the platform, and the `linux-64` and `osx-arm64`
    environments currently share the same env hash -- so the platform segment is the only
    thing keeping those two families apart.
    """

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            ("pixi-425631linux-64-c81dcc", "pixi-425631linux-64"),
            ("pixi-425631osx-arm64-c81dcc", "pixi-425631osx-arm64"),
            ("pixi-a48a75win-64-196ec7", "pixi-a48a75win-64"),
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
            so it can change without warning. Lose the dashes and every key becomes its
            own family, so `keep >= 1` leaves all of them alone -- the pruner does nothing
            rather than deleting across platforms. A reshuffle that keeps the dashes is
            not covered by this: grouping would still split on the last segment, just on
            a segment that may no longer be the per-lock hash.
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

    def test_two_platforms_are_pruned_independently(self):
        """A newer entry on one platform must never evict the newest on another.

        Test scenario:
            The grouping key is family *and* ref. Drop `cache_family` from it and the
            three platforms merge into one bucket, so with keep=2 the newest `win-64`
            entry falls outside the two newest overall and is deleted -- the next
            Windows job then rebuilds its environment from scratch. Two families on one
            ref, keep=1: exactly the older of each is selected and the newest of each
            survives. Checked: grouping by ref alone passes every other test here.
        """
        caches = [
            _cache("pixi-a-linux-64-old", "2026-12-01T00:00:00Z"),
            _cache("pixi-a-linux-64-new", "2026-12-02T00:00:00Z"),
            _cache("pixi-a-win-64-old", "2026-12-03T00:00:00Z"),
            _cache("pixi-a-win-64-new", "2026-12-04T00:00:00Z"),
        ]
        stale = {c["key"] for c in _pruner.select_stale(caches, keep=1)}
        assert stale == {"pixi-a-linux-64-old", "pixi-a-win-64-old"}

    def test_the_defaults_alone_protect_the_srcbuild_caches(self):
        """Called the way the workflow calls it -- no `--prefix` -- srcbuild survives.

        Test scenario:
            `.github/workflows/prune-caches.yml` passes `--repo`, `--keep` and
            `--apply` only, so `_DEFAULT_PREFIX` and `_DEFAULT_KEEP` are the values that
            run in production. The prefix test above passes `prefix` explicitly and so
            cannot see a widened default: with `_DEFAULT_PREFIX = ""` it still passes
            while the scheduled run deletes the superseded `srcbuild-distfiles-*`
            entries the whole workflow exists to keep. The seeder mints one per
            config.sh change, so a family of three is the normal state, not a contrived
            one.
        """
        caches = [
            _cache("srcbuild-distfiles-aaa", "2026-11-01T00:00:00Z"),
            _cache("srcbuild-distfiles-bbb", "2026-11-02T00:00:00Z"),
            _cache("srcbuild-distfiles-ccc", "2026-11-03T00:00:00Z"),
            _cache("pixi-a-linux-64-old", "2026-12-01T00:00:00Z"),
            _cache("pixi-a-linux-64-mid", "2026-12-02T00:00:00Z"),
            _cache("pixi-a-linux-64-new", "2026-12-03T00:00:00Z"),
        ]
        assert [c["key"] for c in _pruner.select_stale(caches)] == [
            "pixi-a-linux-64-old"
        ]

    def test_each_ref_is_pruned_independently(self):
        """A pull request's cache never counts against main's budget, or vice versa."""
        caches = [
            _cache("pixi-a-linux-64-x", "2026-12-01T00:00:00Z", ref="refs/heads/main"),
            _cache(
                "pixi-a-linux-64-y", "2026-12-02T00:00:00Z", ref="refs/pull/9/merge"
            ),
        ]
        assert _pruner.select_stale(caches, keep=1) == []


class TestTheApplyFlagGatesEveryDeletion:
    """Dry run is the default, and `--apply` deletes the selection and nothing else."""

    @pytest.fixture
    def api(self, monkeypatch) -> tuple[list[dict], list[int]]:
        """Stub both API calls out and record every cache id handed to the delete.

        Args:
            monkeypatch: pytest's attribute patcher.

        Returns:
            The cache records `main` will see, and the list the deleted ids land in.
        """
        caches = [
            _cache("pixi-a-linux-64-old", "2026-12-01T00:00:00Z", size=3 * 1024**3),
            _cache("pixi-a-linux-64-new", "2026-12-08T00:00:00Z", size=1024**3),
            _cache("srcbuild-distfiles-aaa", "2026-11-01T00:00:00Z", size=1024**3),
        ]
        deleted: list[int] = []
        monkeypatch.setattr(_pruner, "list_caches", lambda repo: caches)
        monkeypatch.setattr(
            _pruner, "delete_cache", lambda repo, cache_id: deleted.append(cache_id)
        )
        return caches, deleted

    def test_without_apply_nothing_is_deleted(self, api, capsys):
        """The default run reports its selection and calls the delete API zero times.

        Args:
            api: Stubbed cache list plus the recorder of deleted ids.
            capsys: pytest's stdout capture.

        Test scenario:
            A dispatch without `--apply` exists so the pruner can be inspected before
            it is trusted on a timer. Invert the `if args.apply` gate and that
            inspection becomes the deletion it was meant to avoid, irreversibly.
        """
        _, deleted = api
        assert _pruner.main(["--repo", "o/r", "--keep", "1"]) == 0
        assert deleted == [], f"a dry run deleted {deleted}"
        out = capsys.readouterr().out
        assert "would delete pixi-a-linux-64-old" in out, out
        assert "dry run" in out, out

    def test_apply_deletes_exactly_the_selected_entry(self, api, capsys):
        """`--apply` deletes the superseded id only, and reports the freed size.

        Args:
            api: Stubbed cache list plus the recorder of deleted ids.
            capsys: pytest's stdout capture.

        Test scenario:
            keep=1 leaves one `pixi-*` entry superseded; the newest `pixi-*` and the
            `srcbuild-*` entry must both be left alone. The reported total covers every
            cache (5 GiB) while the freed figure covers only the selection (3 GiB), so
            a size summed over the wrong list shows up here.
        """
        caches, deleted = api
        stale_id = next(c["id"] for c in caches if c["key"].endswith("-old"))
        assert _pruner.main(["--repo", "o/r", "--keep", "1", "--apply"]) == 0
        assert deleted == [stale_id], f"expected [{stale_id}], got {deleted}"
        out = capsys.readouterr().out
        assert "3 caches, 5.00 GiB total" in out, out
        assert "after: 2.00 GiB" in out, out


class TestTheCacheListIsReadFromTheRestApi:
    """`list_caches` asks for every page and normalises what `gh` prints back."""

    @pytest.fixture
    def gh(self, monkeypatch) -> tuple[list[dict], list[list[str]]]:
        """Replace `subprocess.run` with a fake `gh` returning a queued payload.

        Args:
            monkeypatch: pytest's attribute patcher.

        Returns:
            A one-element list whose entry is the JSON payload the fake `gh` prints,
            and the list each invocation's argv is recorded into.
        """
        payload: list[dict] = [{}]
        argv: list[list[str]] = []

        def fake_run(args, **kwargs):
            argv.append(list(args))
            return subprocess.CompletedProcess(args, 0, json.dumps(payload[0]), "")

        monkeypatch.setattr(subprocess, "run", fake_run)
        return payload, argv

    def test_a_single_page_arrives_wrapped_in_an_array(self, gh):
        """`--slurp` wraps even one page in an array, and its caches must still iterate.

        Args:
            gh: The fake `gh` fixture: payload slot plus recorded argv.

        Test scenario:
            With `--slurp` the response is always a list of pages, never a bare page
            object, so the reader iterates pages and flattens their `actions_caches`.
            The request must carry `--paginate` too, or only the first 100 caches are
            ever considered.
        """
        payload, argv = gh
        payload[0] = [
            {
                "total_count": 1,
                "actions_caches": [{"id": 7, "key": "pixi-a-linux-64-x"}],
            }
        ]
        caches = _pruner.list_caches("o/r")
        assert [c["id"] for c in caches] == [7], caches
        assert "--paginate" in argv[0], argv[0]
        assert "repos/o/r/actions/caches?per_page=100" in argv[0], argv[0]

    def test_every_page_is_read_not_just_the_first(self, gh):
        """Caches from all pages are returned, so pruning is not capped at one page.

        Args:
            gh: The fake `gh` fixture: payload slot plus recorded argv.

        Test scenario:
            Past `per_page` entries the cache list spans pages, and a reader that kept
            only the first would leave the oldest entries -- the ones most worth
            pruning -- permanently unreachable.
        """
        payload, _ = gh
        payload[0] = [
            {"actions_caches": [{"id": 1, "key": "pixi-a-linux-64-one"}]},
            {"actions_caches": [{"id": 2, "key": "pixi-a-linux-64-two"}]},
        ]
        assert [c["id"] for c in _pruner.list_caches("o/r")] == [1, 2]

    def test_the_request_slurps_so_a_multipage_response_parses(self, gh):
        """`--slurp` is required: without it multi-page output is not valid JSON.

        Args:
            gh: The fake `gh` fixture: payload slot plus recorded argv.

        Test scenario:
            `gh api --paginate` prints one JSON object per page, so `json.loads`
            rejects a multi-page response with "Extra data". Measured on gh 2.104.0
            against this repository at `per_page=10` -- three pages concatenated on a
            single line with no newline between them, giving
            `JSONDecodeError: Extra data: line 1 column 3918 (char 3917)`. `--slurp`
            wraps the pages in one array instead. The failure only appears past 100
            caches, which is precisely when the prune matters.
        """
        payload, argv = gh
        payload[0] = []
        _pruner.list_caches("o/r")
        assert "--slurp" in argv[0], (
            "list_caches dropped --slurp, so `gh api --paginate` prints one object per "
            "page and json.loads raises 'Extra data' on any repo past per_page caches"
        )

    def test_a_repository_with_no_caches_yields_an_empty_list(self, gh):
        """An empty repository returns no records rather than raising.

        Args:
            gh: The fake `gh` fixture: payload slot plus recorded argv.

        Test scenario:
            The cache API omits `actions_caches` when there is nothing to report, and
            the pruner runs daily against whatever state it finds.
        """
        payload, _ = gh
        payload[0] = [{"total_count": 0}]
        assert _pruner.list_caches("o/r") == []

    def test_delete_issues_a_delete_against_the_cache_id(self, gh):
        """One cache is removed by id, with the HTTP method made explicit.

        Args:
            gh: The fake `gh` fixture: payload slot plus recorded argv.

        Test scenario:
            The id is the only safe handle -- a key can name several entries across
            refs, so deleting by key would take out a live cache on another ref.
        """
        _, argv = gh
        _pruner.delete_cache("o/r", 4242)
        assert argv[0] == [
            "gh",
            "api",
            "-X",
            "DELETE",
            "repos/o/r/actions/caches/4242",
        ], argv[0]
