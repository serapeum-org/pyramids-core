"""Guard the cache pruner, whose mistakes are irreversible.

GitHub caps a repository at 10 GB of Actions cache and evicts least-recently-used entries
past that, which is how `srcbuild-distfiles-*` and `srcbuild-glibc-*` -- the caches that
keep a transient upstream 5xx from failing a release wheel build -- get dropped (#1781).

The pruner's first version grouped keys by their TRAILING segment, on the assumption that
it was the per-`pixi.lock` hash. It is the environment set. Against the live inventory that
version selected 16 entries totalling 6.45 GiB, every one of them a current-generation
cache in active use, and the workflow applies on a timer. These tests exist because the
cost of getting the key shape wrong is silent destruction of live CI state, so the shape
itself, the safe-failure direction and the grace period are all pinned.

The real shape, verified by computing `hashFiles` over this repo's lock -- the LF digest is
the live `linux-64`/`osx-arm64` prefix and the CRLF digest the `win-64` one:

    pixi-<64-hex lock digest><arch>-<environments digest>
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "ci" / "prune-pixi-caches.py"
_LOCK = _REPO_ROOT / "pixi.lock"

# Two real digests off this repo's lock; any 64-hex string works for the synthetic cases.
_OTHER = "b" * 64
_NOW = datetime(2026, 12, 8, 18, 0, tzinfo=UTC)


def _load():
    """Import the hyphenated CLI script by path, as the other ci/ guards do."""
    spec = importlib.util.spec_from_file_location("prune_pixi_caches", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_pruner = _load()
_CURRENT = _pruner.current_lock_digests(_LOCK)


def _cache(
    key: str, *, days_old: int = 30, ref: str = "refs/heads/main", size: int = 1
):
    """Build one cache record in the shape the REST API returns."""
    return {
        "id": abs(hash(key)) % 100000,
        "key": key,
        "ref": ref,
        "last_accessed_at": (_NOW - timedelta(days=days_old))
        .isoformat()
        .replace("+00:00", "Z"),
        "size_in_bytes": size,
    }


class TestTheKeyShapeIsReadTheWayTheActionWritesIt:
    """The lock digest is the prefix, not the trailing segment."""

    def test_hash_files_double_hashes_as_github_does(self):
        """`hashFiles` is SHA-256 of the concatenated per-file SHA-256 digests.

        Test scenario:
            A single SHA-256 of the file would not match any live key. This is the
            computation that proved the digest sits in the prefix, so it is pinned.
        """
        import hashlib

        data = b"abc"
        expected = hashlib.sha256(hashlib.sha256(data).digest()).hexdigest()
        assert _pruner.hash_files(data) == expected

    def test_the_live_lock_reproduces_the_prefixes_on_the_real_caches(self):
        """Both digests of this repo's lock are the prefixes GitHub actually used.

        Test scenario:
            These two constants are not decoration -- they are the measurement that
            settled the key shape. The LF digest appears on every live `linux-64` and
            `osx-arm64` entry and the CRLF digest on every `win-64` one, which is why one
            lock generation legitimately owns two prefixes.
        """
        assert _CURRENT == {
            "425631469d0379148f02636c2ba51666dcaa561008fe054cd0408e9372825bbd",
            "a48a75f49313efe6ab1068f240aeaf00b4431bd070f6eea7d1eb98a0b02ea4c8",
        }

    def test_both_line_ending_forms_count_as_current(self):
        """Windows checks the lock out with CRLF, so one generation has two digests.

        Test scenario:
            Treating only the LF digest as current would mark every `win-64` cache
            superseded and delete the whole Windows matrix after the grace period.
        """
        assert len(_CURRENT) == 2

    @pytest.mark.parametrize(
        ("key", "expected"),
        [
            (f"pixi-{'a' * 64}linux-64-{'c' * 64}", "a" * 64),
            (f"pixi-{'a' * 64}osx-arm64-{'c' * 64}", "a" * 64),
            (f"pixi-{'a' * 64}win-64-{'c' * 64}", "a" * 64),
        ],
        ids=["linux", "osx-arm64", "win"],
    )
    def test_the_digest_is_taken_from_the_prefix(self, key: str, expected: str):
        """The 64-hex run straight after `pixi-` is the lock digest, arch appended."""
        assert _pruner.lock_digest_of(key) == expected

    def test_an_unrecognised_shape_yields_no_digest(self):
        """A key that does not match returns None rather than a wrong digest."""
        assert _pruner.lock_digest_of("pixi-not-a-digest") is None


class TestNothingLiveIsEverDeleted:
    """The irreversible half. Each of these passed on the broken version."""

    def test_the_live_inventory_yields_no_deletions(self):
        """Current-generation caches are never selected -- the regression that bit.

        Test scenario:
            This is the exact failure: against the live inventory the first version
            selected 16 entries / 6.45 GiB, all current-generation and all read minutes
            earlier by CI. Keys here mirror the live ones -- one lock digest, three
            arches, several environments each.
        """
        lf, crlf = sorted(_CURRENT)
        caches = [
            _cache(f"pixi-{lf}linux-64-{'1' * 64}"),
            _cache(f"pixi-{lf}linux-64-{'2' * 64}"),
            _cache(f"pixi-{lf}linux-64-{'3' * 64}"),
            _cache(f"pixi-{lf}osx-arm64-{'4' * 64}"),
            _cache(f"pixi-{crlf}win-64-{'5' * 64}"),
            _cache(f"pixi-{crlf}win-64-{'6' * 64}"),
        ]
        assert _pruner.select_stale(caches, _CURRENT, now=_NOW) == []

    def test_an_unrecognised_key_is_kept_not_deleted(self):
        """If the shared action changes its key format, this does nothing.

        Test scenario:
            The key belongs to `python-setup/pixi`, not to this repo, so it can change
            without warning. Failing towards "delete everything unrecognised" would turn
            an upstream rename into a wipe of the whole matrix.
        """
        caches = [_cache("pixi-some-new-format-nobody-planned-for")]
        assert _pruner.select_stale(caches, _CURRENT, now=_NOW) == []

    def test_no_current_digests_refuses_to_select_anything(self):
        """An empty current set would mark every cache superseded, so it raises."""
        with pytest.raises(ValueError, match="refusing to select"):
            _pruner.select_stale([], set(), now=_NOW)

    def test_a_cache_outside_the_prefix_is_never_selected(self):
        """`srcbuild-*` is what the pruner protects; it must be invisible to it."""
        caches = [
            _cache(f"srcbuild-distfiles-{_OTHER}"),
            _cache(f"srcbuild-glibc-x86_64-{_OTHER}"),
            _cache("pre-commit-abc"),
        ]
        assert _pruner.select_stale(caches, _CURRENT, now=_NOW) == []

    def test_a_cache_on_another_ref_is_never_selected(self):
        """A pull request's caches are its own and GitHub removes them on close.

        Test scenario:
            A PR that changes `pixi.lock` legitimately has a non-current digest. Deleting
            it from under an open PR would force that PR to rebuild its environments.
        """
        caches = [_cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", ref="refs/pull/9/merge")]
        assert _pruner.select_stale(caches, _CURRENT, now=_NOW) == []

    def test_a_superseded_cache_inside_the_grace_period_is_kept(self):
        """A job still running on the previous lock keeps its cache for the grace days.

        Test scenario:
            A lock bump lands while a matrix job is mid-flight; that job resolves the old
            lock and wants the old cache. Deleting it the same night would fail the job.
        """
        caches = [_cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=2)]
        assert _pruner.select_stale(caches, _CURRENT, grace_days=7, now=_NOW) == []


class TestASupersededGenerationIsCollected:
    """The pruner must still do its job once a lock generation really is obsolete."""

    def test_a_superseded_cache_past_the_grace_period_is_selected(self):
        """An old lock digest, unread for longer than the grace window, goes."""
        caches = [_cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=30)]
        stale = _pruner.select_stale(caches, _CURRENT, grace_days=7, now=_NOW)
        assert [c["key"] for c in stale] == [f"pixi-{_OTHER}linux-64-{'c' * 64}"]

    def test_every_environment_of_a_superseded_generation_goes(self):
        """A whole obsolete generation is collected, not just one of its entries.

        Test scenario:
            13 environments are declared, so an obsolete generation leaves up to 13
            entries per arch behind. Collecting one and keeping twelve would reclaim
            almost nothing.
        """
        caches = [
            _cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}", days_old=30)
            for i in range(1, 4)
        ]
        assert len(_pruner.select_stale(caches, _CURRENT, grace_days=7, now=_NOW)) == 3


class TestTheCacheListIsReadFromTheRestApi:
    """`list_caches` asks for every page and `delete_cache` removes one by id."""

    @pytest.fixture
    def gh(self, monkeypatch) -> tuple[list, list[list[str]]]:
        """Replace `subprocess.run` with a fake `gh` returning a queued payload.

        Args:
            monkeypatch: pytest's attribute patcher.

        Returns:
            A one-element list whose entry is the JSON payload the fake `gh` prints, and
            the list each invocation's argv is recorded into.
        """
        payload: list = [[]]
        argv: list[list[str]] = []

        def fake_run(args, **kwargs):
            argv.append(list(args))
            return subprocess.CompletedProcess(args, 0, json.dumps(payload[0]), "")

        monkeypatch.setattr(subprocess, "run", fake_run)
        return payload, argv

    def test_every_page_is_read_not_just_the_first(self, gh):
        """Caches from all pages are returned, so pruning is not capped at one page."""
        payload, _ = gh
        payload[0] = [
            {"actions_caches": [{"id": 1, "key": "pixi-a"}]},
            {"actions_caches": [{"id": 2, "key": "pixi-b"}]},
        ]
        assert [c["id"] for c in _pruner.list_caches("o/r")] == [1, 2]

    def test_the_request_slurps_so_a_multipage_response_parses(self, gh):
        """`--slurp` is required: without it multi-page output is not valid JSON.

        Test scenario:
            `gh api --paginate` prints one JSON object per page, so `json.loads` rejects a
            multi-page response with "Extra data" -- measured on gh 2.104.0 against this
            repository at `per_page=10`, which yields three pages. The failure appears
            only past 100 caches, which is precisely when the prune matters.
        """
        payload, argv = gh
        payload[0] = []
        _pruner.list_caches("o/r")
        assert "--slurp" in argv[0], argv[0]
        assert "--paginate" in argv[0], argv[0]

    def test_a_repository_with_no_caches_yields_an_empty_list(self, gh):
        """The API omits `actions_caches` when there is nothing to report."""
        payload, _ = gh
        payload[0] = [{"total_count": 0}]
        assert _pruner.list_caches("o/r") == []

    def test_delete_issues_a_delete_against_the_cache_id(self, gh):
        """One cache is removed by id, with the HTTP method made explicit.

        Test scenario:
            The id is the only safe handle -- a key can name several entries across refs,
            so deleting by key could take out a live cache on another ref.
        """
        _, argv = gh
        _pruner.delete_cache("o/r", 4242)
        assert argv[0] == [
            "gh",
            "api",
            "-X",
            "DELETE",
            "repos/o/r/actions/caches/4242",
        ]


class TestTheApplyFlagGatesEveryDeletion:
    """A dry run must touch nothing, and one failure must not strand the rest."""

    @pytest.fixture
    def api(self, monkeypatch) -> tuple[list[dict], list[int]]:
        """Patch the module's own `gh` helpers; returns the cache list and deleted ids."""
        caches = [
            _cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=30, size=2**30),
            _cache(f"pixi-{_OTHER}win-64-{'d' * 64}", days_old=30, size=2**30),
        ]
        deleted: list[int] = []
        monkeypatch.setattr(_pruner, "list_caches", lambda repo: caches)
        monkeypatch.setattr(
            _pruner, "delete_cache", lambda repo, cid: deleted.append(cid)
        )
        monkeypatch.setattr(_pruner, "current_lock_digests", lambda lock: _CURRENT)
        return caches, deleted

    def test_without_apply_nothing_is_deleted(self, api, capsys):
        """A dry run reports what it would remove and removes none of it."""
        _, deleted = api
        assert _pruner.main(["--repo", "o/r"]) == 0
        assert deleted == []
        assert "would delete" in capsys.readouterr().out

    def test_apply_deletes_exactly_the_selected_entries(self, api, capsys):
        """With `--apply` every selected id is deleted and nothing else is."""
        caches, deleted = api
        assert _pruner.main(["--repo", "o/r", "--apply"]) == 0
        assert deleted == [c["id"] for c in caches]
        assert "deleting" in capsys.readouterr().out

    def test_one_failed_deletion_does_not_strand_the_rest(
        self, api, capsys, monkeypatch
    ):
        """A failure is reported with gh's stderr and the remaining entries still go.

        Test scenario:
            `capture_output=True` means the exception's stderr is the only explanation
            there is, and abandoning the loop on the first failure would leave the
            reclaim half-done every night until someone read the log.
        """
        caches, deleted = api
        first = caches[0]["id"]

        def flaky(repo, cid):
            if cid == first:
                raise subprocess.CalledProcessError(1, "gh", stderr="HTTP 404")
            deleted.append(cid)

        monkeypatch.setattr(_pruner, "delete_cache", flaky)
        assert _pruner.main(["--repo", "o/r", "--apply"]) == 1
        assert deleted == [caches[1]["id"]]
        assert "HTTP 404" in capsys.readouterr().err
