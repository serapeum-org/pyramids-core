"""Guard the cache pruner, whose mistakes are irreversible.

GitHub caps a repository at 10 GB of Actions cache and evicts least-recently-used entries
past that, which is how `srcbuild-distfiles-*` and `srcbuild-glibc-*` -- the caches that
keep a transient upstream 5xx from failing a release wheel build -- get dropped (#1781).

The pruner's first version grouped keys by their TRAILING segment, on the assumption that
it was the per-`pixi.lock` hash. It is the environment set. Replayed against the live
inventory on 2026-12-08 that version selected 17 of the 23 entries, 6.80 GiB, every one of
them a current-generation cache read by CI minutes earlier, and the workflow applies on a
timer. These tests exist because the cost of getting the key shape wrong is silent
destruction of live CI state, so the shape itself, the safe-failure direction and the
grace period are all pinned.

The real shape, verified by computing `hashFiles` over this repo's lock -- the LF digest is
the live `linux-64`/`osx-arm64` prefix and the CRLF digest the `win-64` one:

    pixi-<64-hex lock digest><arch>-<environments digest>
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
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
    key: str, *, days_old: float = 30, ref: str = "refs/heads/main", size: int = 1
):
    """Build one cache record in the shape the REST API returns."""
    return {
        # A stable id: hash() is salted per interpreter, so ids would differ run to
        # run and any assertion on them would be irreproducible.
        "id": int(hashlib.sha256(key.encode()).hexdigest()[:8], 16),
        "key": key,
        "ref": ref,
        "last_accessed_at": (_NOW - timedelta(days=days_old))
        .isoformat()
        .replace("+00:00", "Z"),
        "size_in_bytes": size,
    }


def _patch_api(monkeypatch, caches: list[dict], deleted: list[int]) -> None:
    """Point main() at a synthetic inventory and record the ids it deletes.

    Args:
        monkeypatch: pytest's attribute patcher.
        caches: The inventory `list_caches` should return.
        deleted: The list each deleted cache id is appended to.
    """
    monkeypatch.setattr(_pruner, "list_caches", lambda repo: caches)
    monkeypatch.setattr(_pruner, "delete_cache", lambda repo, cid: deleted.append(cid))
    monkeypatch.setattr(_pruner, "current_lock_digests", lambda lock: _CURRENT)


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

    def test_the_lock_digest_is_what_the_cache_key_carries(self):
        """A digest computed from the live lock is shaped like the one in a real key.

        Test scenario:
            The measurement that settled the key shape was that the LF digest of this
            repo's lock is the prefix of every live `linux-64` and `osx-arm64` entry and
            the CRLF digest the prefix of every `win-64` one. That measurement is
            recorded in the module docstring and in `docs/how-to/wheel-build-flow.md`;
            it is deliberately NOT asserted here as two literal digests.

            Pinning the literals would redden the whole matrix on the next dependency
            bump -- `pixi.lock` changed 21 times in 90 days, this module is
            `pytest.mark.core` so every push runs it, and any one-byte change rotates
            both digests. The invariants that actually matter are lock-independent and
            covered by the tests either side of this one: two digests per generation,
            and extraction from the prefix rather than the trailing segment.
        """
        for digest in _CURRENT:
            assert len(digest) == 64, digest
            assert set(digest) <= set("0123456789abcdef"), digest
            assert _pruner.lock_digest_of(f"pixi-{digest}linux-64-{'c' * 64}") == digest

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

    @pytest.mark.parametrize(
        "key",
        [
            f"pixi-{'a' * 128}linux-64-{'c' * 64}",
            f"pixi-{'a' * 65}linux-64-{'c' * 64}",
        ],
        ids=["sha512-width", "one-char-wider"],
    )
    def test_a_digest_wider_than_64_hex_is_not_truncated_to_a_wrong_one(self, key: str):
        """A longer hash upstream must read as unrecognised, not as its first 64 chars.

        Test scenario:
            The digest group is anchored on both sides. Without the trailing boundary a
            key carrying a wider hash -- what a switch away from sha256 in `hashFiles` or
            in the shared action would produce -- still matches, and the truncated prefix
            is a digest that can never be current. Every entry on `main` would then be
            selected the moment the grace period elapsed. See the companion assertion in
            `TestNothingLiveIsEverDeleted` for that consequence.
        """
        assert _pruner.lock_digest_of(key) is None


class TestNothingLiveIsEverDeleted:
    """The irreversible half. Each of these passed on the broken version."""

    def test_the_live_inventory_yields_no_deletions(self):
        """Current-generation caches are never selected -- the regression that bit.

        Test scenario:
            This is the exact failure: replayed against the live inventory the first
            version selected 17 of the 23 entries, 6.80 GiB, all current-generation and
            all read minutes earlier by CI. Keys here mirror the live ones -- one lock
            digest, three arches, several environments each.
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

    @pytest.mark.parametrize(
        ("days_old", "selected"),
        [(6, False), (7, False), (8, True)],
        ids=["inside", "exactly-at-the-cutoff", "past"],
    )
    def test_the_grace_period_boundary_resolves_towards_keeping(
        self, days_old: int, selected: bool
    ):
        """An entry read exactly `grace_days` ago is kept; one older goes.

        Args:
            days_old: How long ago the entry was last read.
            selected: Whether it should be selected for deletion.

        Test scenario:
            The comparison is strict, so the boundary day itself is still protected. The
            error that matters is only in one direction -- deleting a day early can pull a
            cache from under a job that is still reading it, while keeping one a day
            longer costs nothing but space.
        """
        caches = [_cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=days_old)]
        stale = _pruner.select_stale(caches, _CURRENT, grace_days=7, now=_NOW)
        assert bool(stale) is selected, f"days_old={days_old} selected {stale}"

    def test_the_default_grace_still_covers_a_job_on_the_previous_lock(self):
        """The default grace has a floor as well as a ceiling: 36 hours is protected.

        Test scenario:
            `TestTheJobCanActuallyReclaimSomething` pins the default BELOW GitHub's 7-day
            eviction, and nothing pinned it above anything. Mutated to 0 the whole suite
            stayed green -- and at 0 the cutoff is `now`, so every superseded entry is
            selected the first time it is seen, including one a matrix job resolved an
            hour ago and is still restoring. That job is the only reason the grace exists,
            so the floor is the half of the range that protects it.

            36 hours is the discriminating age: kept at a 2-day grace, selected at 1 or 0.
        """
        caches = [_cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=1.5)]
        assert _pruner._DEFAULT_GRACE_DAYS >= 2, (
            f"the grace default is {_pruner._DEFAULT_GRACE_DAYS} days, which leaves a job "
            "that started against the previous lock under two days to finish before its "
            "cache is deleted from under it"
        )
        assert _pruner.select_stale(caches, _CURRENT, now=_NOW) == [], (
            "an entry read 36 hours ago must survive the default grace"
        )

    def test_a_wider_digest_does_not_make_the_whole_inventory_superseded(self):
        """An upstream hash-width change must prune nothing, not everything.

        Test scenario:
            This is the consequence of the unanchored-digest case. If the key shape's
            digest is read by truncation, the inventory's digests all stop matching
            `current` at once and the entire matrix on `main` is selected after the grace
            period -- an upstream rename turning into a wipe, which is the exact failure
            direction the keep-unrecognised rule exists to prevent.
        """
        caches = [
            _cache(f"pixi-{'a' * 128}linux-64-{str(i) * 64}", days_old=30)
            for i in range(1, 4)
        ]
        assert _pruner.select_stale(caches, _CURRENT, now=_NOW) == []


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

    def test_one_generation_is_collected_while_the_other_survives_beside_it(self):
        """The realistic post-bump inventory: old and new generations share the list.

        Test scenario:
            Every other case here is all-current or all-superseded, which a rule that
            answered "all" or "none" would still pass. After a lock bump both generations
            are present at once, and the pruner has to partition them: the three
            superseded entries go, and the three current ones -- including the `win-64`
            one keyed on the CRLF digest -- stay.
        """
        lf, crlf = sorted(_CURRENT)
        live = [
            _cache(f"pixi-{lf}linux-64-{'1' * 64}", days_old=30),
            _cache(f"pixi-{lf}osx-arm64-{'2' * 64}", days_old=30),
            _cache(f"pixi-{crlf}win-64-{'3' * 64}", days_old=30),
        ]
        old = [
            _cache(f"pixi-{_OTHER}linux-64-{'1' * 64}", days_old=30),
            _cache(f"pixi-{_OTHER}osx-arm64-{'2' * 64}", days_old=30),
            _cache(f"pixi-{_OTHER}win-64-{'3' * 64}", days_old=30),
        ]
        stale = _pruner.select_stale(live + old, _CURRENT, grace_days=7, now=_NOW)
        assert [c["key"] for c in stale] == [c["key"] for c in old]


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
        """Patch the module's own `gh` helpers; returns the stale ids and deleted ids.

        The inventory carries six current-generation entries alongside the two superseded
        ones, so the blast-radius bound is not what these tests exercise. With a
        stale-only inventory the proportion check fires and `main` aborts before the apply
        gate is reached, which would make these pass or fail for the wrong reason.

        Args:
            monkeypatch: pytest's attribute patcher.

        Returns:
            The two superseded records, and the list deleted ids are appended to.
        """
        lf = sorted(_CURRENT)[0]
        stale = [
            _cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=30, size=2**30),
            _cache(f"pixi-{_OTHER}win-64-{'d' * 64}", days_old=30, size=2**30),
        ]
        current = [
            _cache(f"pixi-{lf}linux-64-{str(i) * 64}", days_old=0) for i in range(6)
        ]
        deleted: list[int] = []
        monkeypatch.setattr(_pruner, "list_caches", lambda repo: stale + current)
        monkeypatch.setattr(
            _pruner, "delete_cache", lambda repo, cid: deleted.append(cid)
        )
        monkeypatch.setattr(_pruner, "current_lock_digests", lambda lock: _CURRENT)
        return stale, deleted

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

    def test_a_fully_current_inventory_applies_cleanly_and_deletes_nothing(
        self, monkeypatch, capsys
    ):
        """Today's real state: every entry is current, so `--apply` removes none of it.

        Test scenario:
            Measured 2026-12-08, all 23 live `pixi-*` entries carried the current lock
            digest. That is the inventory the scheduled job -- which runs with `--apply`
            -- meets every night until the lock next changes, and the only other main()
            case here is one with deletions queued. It must exit 0, say so, and call
            `delete_cache` zero times.
        """
        lf, crlf = sorted(_CURRENT)
        caches = [
            _cache(f"pixi-{lf}linux-64-{'1' * 64}", days_old=30),
            _cache(f"pixi-{crlf}win-64-{'2' * 64}", days_old=30),
        ]
        deleted: list[int] = []
        monkeypatch.setattr(_pruner, "list_caches", lambda repo: caches)
        monkeypatch.setattr(
            _pruner, "delete_cache", lambda repo, cid: deleted.append(cid)
        )
        monkeypatch.setattr(_pruner, "current_lock_digests", lambda lock: _CURRENT)

        assert _pruner.main(["--repo", "o/r", "--apply"]) == 0
        out = capsys.readouterr().out
        assert deleted == [], f"a current-generation entry was deleted: {deleted}"
        assert "nothing superseded" in out, out

    def test_the_grace_days_option_reaches_the_decision(self, api, monkeypatch):
        """`--grace-days` is forwarded, not re-defaulted inside main().

        Test scenario:
            The workflow exposes `grace-days` as a dispatch input and passes it on every
            run. If main() dropped it the decision would silently fall back to 7, so a
            maintainer who asked for 30 would get deletions 23 days early.
        """
        seen: dict = {}

        def spy(caches, current, **kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(_pruner, "select_stale", spy)
        assert _pruner.main(["--repo", "o/r", "--grace-days", "30"]) == 0
        assert seen["grace_days"] == 30, seen
        assert seen["prefix"] == "pixi-", seen
        assert seen["ref"] == "refs/heads/main", seen


class TestTheJobCanActuallyReclaimSomething:
    """A grace period at GitHub's own threshold makes the whole job a no-op."""

    def test_the_grace_default_is_shorter_than_githubs_own_eviction(self):
        """The default must leave a window before GitHub evicts the entry itself.

        Test scenario:
            GitHub's documented policy is "GitHub will remove any cache entries that have
            not been accessed in over 7 days", keyed on the same `last_accessed_at` this
            script reads. At a 7-day grace the two collapse and nothing is ever
            reclaimable: a superseded entry is never read again, so it reaches day 7 and
            GitHub evicts it exactly when this becomes willing to, while an entry that is
            read keeps refreshing the timestamp and never leaves the window.

            So the default is not a comfort setting -- a value of 7 or more silently
            reduces the script, its workflow and these tests to decoration.
        """
        assert _pruner._DEFAULT_GRACE_DAYS < 7, (
            f"the grace default is {_pruner._DEFAULT_GRACE_DAYS} days, which is at or "
            "past GitHub's own 7-day inactivity eviction, so a superseded entry is "
            "removed by GitHub before this job is ever willing to touch it and nothing "
            "is reclaimable"
        )

    def test_a_superseded_entry_is_collected_inside_githubs_window(self):
        """At the default grace, a 3-day-old superseded entry is already selectable."""
        caches = [_cache(f"pixi-{_OTHER}linux-64-{'c' * 64}", days_old=3)]
        stale = _pruner.select_stale(caches, _CURRENT, now=_NOW)
        assert len(stale) == 1, "a 3-day-old superseded entry should be collectable"


class TestOneRunCannotDeleteTheInventory:
    """A runtime bound on the irreversible action, not just unit tests on the rule."""

    def test_a_selection_over_the_limit_is_refused(self):
        """More entries than `--max-delete` is reported as a breach, not deleted."""
        stale = [_cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}") for i in range(9)]
        assert _pruner.check_blast_radius(stale, stale, 8) is not None

    def test_a_selection_within_the_limit_is_allowed(self):
        """A plausible backlog passes the bound untouched."""
        stale = [_cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}") for i in range(3)]
        caches = stale + [
            _cache(f"pixi-{_OTHER}win-64-{str(i) * 64}") for i in range(9)
        ]
        assert _pruner.check_blast_radius(stale, caches, 8) is None

    def test_over_half_the_inventory_is_refused_even_under_the_limit(self):
        """The proportion check catches a mis-read key on a small inventory.

        Test scenario:
            Round 1's rule selected 17 of 23 entries. A flat count limit alone would let a
            similar rule through on any inventory smaller than the limit, which is exactly
            the state a fresh repository or a trimmed matrix is in.
        """
        stale = [_cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}") for i in range(3)]
        assert _pruner.check_blast_radius(stale, stale, 8) is not None

    def test_apply_aborts_without_deleting_when_the_bound_is_breached(
        self, monkeypatch
    ):
        """The bound is enforced before any deletion, not after the first few.

        Test scenario:
            This is the property that would have stopped round 1's rule in production:
            every unit test it had agreed with the same wrong grouping, so only a runtime
            bound could have refused it.
        """
        caches = [
            _cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}", days_old=30)
            for i in range(9)
        ]
        deleted: list[int] = []
        monkeypatch.setattr(_pruner, "list_caches", lambda repo: caches)
        monkeypatch.setattr(
            _pruner, "delete_cache", lambda repo, cid: deleted.append(cid)
        )
        monkeypatch.setattr(_pruner, "current_lock_digests", lambda lock: _CURRENT)

        assert _pruner.main(["--repo", "o/r", "--apply", "--max-delete", "8"]) == 2
        assert deleted == [], "the bound must abort before any deletion"

    @pytest.mark.parametrize(
        ("n_stale", "n_caches", "limit", "breached"),
        [
            (8, 30, 8, False),
            (9, 30, 8, True),
            (4, 8, 8, False),
            (5, 8, 8, True),
            (6, 12, 0, False),
            (7, 12, 0, True),
            (7, 12, -1, True),
            (0, 0, 8, False),
        ],
        ids=[
            "exactly-at-the-limit",
            "one-over-the-limit-but-under-half",
            "exactly-half-the-inventory",
            "one-over-half-the-inventory",
            "limit-disabled-under-half",
            "limit-disabled-over-half",
            "negative-limit-over-half",
            "empty-inventory",
        ],
    )
    def test_the_two_bounds_resolve_as_documented_at_every_boundary(
        self, n_stale: int, n_caches: int, limit: int, breached: bool
    ):
        """Both rules are checked at their edges, and each is pinned on its own.

        Args:
            n_stale: How many entries the selection holds.
            n_caches: How many entries the whole inventory holds.
            limit: The `--max-delete` value.
            breached: Whether the run must be refused.

        Test scenario:
            The count rule and the proportion rule are separate properties, and every
            earlier case here breached BOTH at once -- `9 of 9` and `3 of 3` trip the
            proportion rule whatever the limit is. So with the count branch deleted the
            suite stayed green, and the flat bound -- the one the message tells the
            maintainer to raise -- was unguarded. `9 of 30` is under half the inventory,
            so only the count rule can refuse it, and `5 of 8` is under the limit, so only
            the proportion rule can.

            Both edges resolve towards acting: a selection exactly AT the limit, and one
            exactly half the inventory, are allowed; one more of either is refused.

            A non-positive limit disables the count rule only. The proportion floor still
            holds, which is what stops `--max-delete 0` -- a plausible reading of
            "non-positive disables the check" as "unlimited" -- from removing the bound
            altogether.
        """
        stale = [
            _cache(f"pixi-{_OTHER}linux-64-{i:064d}", days_old=30)
            for i in range(n_stale)
        ]
        lf = sorted(_CURRENT)[0]
        caches = stale + [
            _cache(f"pixi-{lf}linux-64-{i:064d}") for i in range(n_caches - n_stale)
        ]
        reason = _pruner.check_blast_radius(stale, caches, limit)
        assert (reason is not None) is breached, (
            f"{n_stale} of {n_caches} at limit {limit}: expected "
            f"{'a refusal' if breached else 'no refusal'}, got {reason!r}"
        )

    def test_the_default_bound_is_what_the_unattended_run_is_held_to(
        self, monkeypatch, capsys
    ):
        """The scheduled job passes no `--max-delete`, so the default is the real bound.

        Test scenario:
            The workflow invokes the script with `--repo`, `--lock`, `--grace-days` and
            `--apply` and nothing else, so `_DEFAULT_MAX_DELETE` is the bound every
            unattended night is held to -- and no test reached it. Nine superseded entries
            in a thirty-entry inventory breaches the count rule and not the proportion one,
            so the abort here can only come from the default count bound: with that branch
            removed, with main() passing a constant instead of `args.max_delete`, or with
            the default raised, the earlier suite stayed green on all 37 tests.

            The refusal must also carry the selection, because its own message tells the
            maintainer to re-run "once the list below looks right" -- a refusal that names
            no entries cannot be judged, only overridden. And raising the bound as
            instructed must then let that same selection through, or the advice is a
            dead end.
        """
        stale = [
            _cache(f"pixi-{_OTHER}linux-64-{i:064d}", days_old=30) for i in range(9)
        ]
        lf = sorted(_CURRENT)[0]
        caches = stale + [
            _cache(f"pixi-{lf}linux-64-{i:064d}", days_old=30) for i in range(21)
        ]
        deleted: list[int] = []
        _patch_api(monkeypatch, caches, deleted)

        assert _pruner.main(["--repo", "o/r", "--apply"]) == 2
        err = capsys.readouterr().err
        assert deleted == [], (
            f"the default bound must abort before any deletion: {deleted}"
        )
        assert "ABORTED" in err, err
        for cache in stale:
            assert cache["key"] in err, f"{cache['key']} is missing from the refusal"

        assert _pruner.main(["--repo", "o/r", "--apply", "--max-delete", "9"]) == 0
        assert deleted == [c["id"] for c in stale], (
            "raising the bound, as the refusal instructs, must apply the same selection"
        )

    def test_the_max_delete_option_reaches_the_decision(self, monkeypatch):
        """`--max-delete` is forwarded, not re-defaulted inside main().

        Test scenario:
            Three superseded entries in a twenty-entry inventory is inside every default
            bound, so at `--max-delete 2` the flag itself is the only thing that can
            refuse the run. main() ignoring the option and passing a constant left the
            earlier suite green, which is the same blind spot `--grace-days` has its own
            test for. Dropping the flag the other way -- refusing a run the maintainer
            allowed -- is the second assertion.
        """
        stale = [
            _cache(f"pixi-{_OTHER}linux-64-{i:064d}", days_old=30) for i in range(3)
        ]
        lf = sorted(_CURRENT)[0]
        caches = stale + [
            _cache(f"pixi-{lf}linux-64-{i:064d}", days_old=30) for i in range(17)
        ]
        deleted: list[int] = []
        _patch_api(monkeypatch, caches, deleted)

        assert _pruner.main(["--repo", "o/r", "--apply", "--max-delete", "2"]) == 2
        assert deleted == [], f"a lowered --max-delete must be honoured: {deleted}"

        assert _pruner.main(["--repo", "o/r", "--apply"]) == 0
        assert deleted == [c["id"] for c in stale]

    def test_unrelated_caches_do_not_buy_headroom_to_delete_candidates(
        self, monkeypatch
    ):
        """Padding the inventory must not make a destructive selection acceptable.

        Test scenario:
            `select_stale` only ever considers keys matching `--prefix` on `--ref`, so the
            proportion that matters is "how much of what I could delete am I deleting".
            An earlier version divided by the whole inventory instead, which let caches
            this script must never touch -- `srcbuild-*`, whose survival is the point of
            #1781, and every pull request's own scope -- act as padding that bought room
            to delete live ones. Measured then: the same six-entry selection, every
            `pixi-*` cache on the ref, was refused against a six-cache inventory and
            ALLOWED once six `srcbuild-*` entries sat beside it.

            Driven through `main` rather than through `check_blast_radius` directly,
            because the defect was in which list the caller passed, not in the rule.
        """
        stale = [
            _cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}", days_old=30)
            for i in range(6)
        ]
        padding = [_cache(f"srcbuild-glibc-{i}", days_old=30) for i in range(6)]
        deleted: list[int] = []

        for inventory, label in ((stale, "bare"), (stale + padding, "padded")):
            deleted.clear()
            monkeypatch.setattr(_pruner, "list_caches", lambda repo, i=inventory: i)
            monkeypatch.setattr(
                _pruner, "delete_cache", lambda repo, cid: deleted.append(cid)
            )
            monkeypatch.setattr(_pruner, "current_lock_digests", lambda lock: _CURRENT)

            assert _pruner.main(["--repo", "o/r", "--apply"]) == 2, label
            assert deleted == [], (
                f"{label}: six of six candidates were deleted. Padding the inventory with "
                f"caches the pruner never considers must not buy headroom -- the "
                f"proportion rule has to divide by the candidates that passed the "
                f"prefix/ref filter, not by every cache in the repository"
            )

    def test_the_dry_run_reports_the_breach_the_apply_run_would_refuse(
        self, monkeypatch, capsys
    ):
        """The preview must say what the real run will do, including that it will refuse.

        Test scenario:
            The dry run is the review mechanism -- it is what someone reads before
            trusting the nightly job. If it prints `would delete ...` and `ok` for a
            selection `--apply` aborts on, it describes a plan that will never happen, and
            the reader acts on a preview that disagrees with reality. A preview that
            disagrees is worse than no preview.

            The dry run still exits 0, because nothing was attempted and there is no
            failure to report; only the applying run exits 2.
        """
        caches = [
            _cache(f"pixi-{_OTHER}linux-64-{str(i) * 64}", days_old=30)
            for i in range(9)
        ]
        deleted: list[int] = []
        _patch_api(monkeypatch, caches, deleted)

        assert _pruner.main(["--repo", "o/r"]) == 0
        output = capsys.readouterr()

        assert deleted == [], "a dry run must not delete"
        combined = output.out + output.err
        assert "refusing to delete 9 entries" in combined, (
            "the dry run did not report the breach itself, so the preview describes a "
            "plan --apply will abort on. Asserting on the full message, not just the "
            "word 'refuse', because the closing summary line also contains that word "
            "and would mask a regression here"
        )
        assert "would refuse" in combined, (
            "a dry run must say it *would* refuse, in the conditional"
        )
        assert "ABORTED" not in combined, (
            "a dry run must not report itself as aborted -- nothing was attempted"
        )


class TestTheWorkflowRunsTheScriptTheWayItWasGuarded:
    """The guard is on the script's constants; the job passes values of its own."""

    _WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "prune-caches.yml"

    def test_the_grace_the_workflow_passes_is_the_guarded_default(self):
        """The YAML literal, not the script constant, is what the nightly run uses.

        Test scenario:
            The job always passes `--grace-days`, so `_DEFAULT_GRACE_DAYS` is never read
            in CI and the assertion pinning it under GitHub's 7-day eviction does not
            reach the value that is. Both copies of the number live in this YAML -- the
            dispatch input's default and the `GRACE_DAYS` fallback a scheduled run takes,
            since `inputs.grace-days` is empty on a schedule. A later "let's be careful"
            bump of either back to 7 restores exactly the no-op the short grace was
            shortened to escape, with every test still green. So the YAML has to agree
            with the constant the reasoning is attached to.
        """
        text = self._WORKFLOW.read_text(encoding="utf-8")
        default = str(_pruner._DEFAULT_GRACE_DAYS)
        fallback = re.search(r"GRACE_DAYS:.*?\|\|\s*'(\d+)'", text)
        dispatch = re.search(r"grace-days:.*?default:\s*\"(\d+)\"", text, re.S)
        assert fallback is not None, "could not find the GRACE_DAYS fallback in the job"
        assert dispatch is not None, "could not find the grace-days dispatch default"
        assert fallback.group(1) == default, (
            f"a scheduled run passes --grace-days {fallback.group(1)} while the guarded "
            f"default is {default}; at 7 or more GitHub evicts a superseded entry before "
            "this job is willing to, so nothing is ever reclaimed"
        )
        assert dispatch.group(1) == default, (
            f"the dispatch input defaults to {dispatch.group(1)}, not {default}"
        )

    def test_the_checkout_is_pinned_so_the_lock_and_the_candidates_agree(self):
        """The lock that defines `current` must come from the ref being pruned.

        Test scenario:
            `--ref` defaults to `refs/heads/main`, so the candidate set is always main's
            caches. `workflow_dispatch` lets the caller choose the checked-out ref, and
            an unpinned checkout would then hash a feature branch's `pixi.lock` -- making
            every one of main's live entries read as superseded. A dispatch with apply
            ticked would delete up to `--max-delete` of them. One YAML line prevents it
            and nothing else does.
        """
        text = self._WORKFLOW.read_text(encoding="utf-8")
        assert "ref: ${{ github.event.repository.default_branch }}" in text, (
            "the checkout is not pinned to the default branch, so a dispatch from "
            "another ref would compare main's caches against that ref's pixi.lock"
        )
