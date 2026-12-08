#!/usr/bin/env python3
"""Delete `pixi-*` Actions caches left behind by superseded `pixi.lock` generations.

GitHub caps a repository at 10 GB of Actions cache and evicts least-recently-used entries
once that is passed, which is how `srcbuild-distfiles-*` and `srcbuild-glibc-*` -- the
caches that stop a transient upstream 5xx from failing a release wheel build -- get dropped
(#1781).

**What this does and does not buy you.** Measured 2026-12-08 19:30 UTC: all 23 live
`pixi-*` entries carried the current lock hash, so a dry run frees nothing. The 9.02 GiB
they hold is live matrix state -- one entry per declared environment (13 of them) per arch
CI builds on, three of the five platforms the manifest declares -- not accumulated cruft.
The count climbs as the matrix fills in (21 entries / 8.36 GiB an hour earlier the same
day), so re-measure rather than trusting it; what holds is that none of it is superseded.
It reclaims space only once `pixi.lock` changes and the previous generation ages past the
grace period. Keeping `srcbuild-*` resident needs less to be cached, or a larger quota;
that is not what this script is for.

**The key shape, which is easy to get backwards.** The shared `python-setup/pixi` action
keys on `hashFiles('pixi.lock')`, and `setup-pixi` appends the conda arch and a hash of the
selected environments:

    pixi-<64-hex lock digest><arch>-<environments digest>
    pixi-425631...825bbdlinux-64-c81dcc...

The lock digest is the PREFIX, with no separator before the arch, and the trailing segment
is the environment set -- `dev`, `docs`, `py311`, one entry each. Verified by computing
`hashFiles` over this repo's lock: the LF digest equals the live `linux-64` and `osx-arm64`
prefix, and the CRLF digest -- Windows checks out with CRLF -- equals the `win-64` prefix.
Grouping by the trailing segment instead would treat all 13 environments of a platform as
redundant copies of one another and delete the live ones.

Dry-run by default; pass `--apply` to delete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

_DEFAULT_PREFIX = "pixi-"
# 2 days, not 7, and the difference is the whole point of the job. GitHub's own policy is
# "GitHub will remove any cache entries that have not been accessed in over 7 days", keyed on
# the same `last_accessed_at` this script reads. At a 7-day grace the two collapse: a
# superseded entry is never read again, so it reaches day 7 and GitHub evicts it exactly when
# this becomes willing to -- while an entry that IS read keeps refreshing the timestamp and
# never leaves the window. Nothing is ever reclaimable. A 2-day grace leaves a five-day window
# in which this collects a superseded generation before GitHub would, while still covering a
# job that started against the previous lock.
_DEFAULT_GRACE_DAYS = 2
_DEFAULT_REF = "refs/heads/main"
_DEFAULT_MAX_DELETE = 8
# The lock digest runs from just after the prefix to the arch, with no separator between.
# The trailing lookahead makes the digest exactly 64 hex wide: without it a key carrying a
# LONGER hash -- what a switch away from sha256 upstream would produce -- still matches, and
# the truncated first 64 characters are a digest that can never be current, so every entry
# would be selected for deletion. Requiring the run to end keeps such a key unrecognised,
# which is the direction that does nothing.
_LOCK_DIGEST = re.compile(r"^(?P<prefix>[a-z]+-)(?P<digest>[0-9a-f]{64})(?![0-9a-f])")


def hash_files(data: bytes) -> str:
    """Return GitHub's `hashFiles()` digest for a single file's bytes.

    `hashFiles` takes the SHA-256 of each file, concatenates those raw digests and takes
    the SHA-256 of the result -- so for one file it is a double hash, not a single one.

    Args:
        data: The file's bytes, with the line endings the runner would check out.

    Returns:
        The 64-character hex digest that appears in the cache key.
    """
    return hashlib.sha256(hashlib.sha256(data).digest()).hexdigest()


def current_lock_digests(lock: Path) -> set[str]:
    """Return every `hashFiles` digest the current `pixi.lock` can produce.

    Two, not one: Linux and macOS runners check the lock out with LF endings and Windows
    with CRLF, so one lock generation legitimately owns two prefixes. Treating only the LF
    digest as current would mark every `win-64` cache superseded.

    Args:
        lock: Path to `pixi.lock`.

    Returns:
        The LF and CRLF digests.

    Raises:
        OSError: If `lock` cannot be read -- a `--lock` pointing at a path the checkout
            does not have, which must fail loudly rather than yield an empty digest set.
    """
    lf = lock.read_bytes().replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return {hash_files(lf), hash_files(crlf)}


def lock_digest_of(key: str) -> str | None:
    """Return the lock digest a cache key carries, or None if the shape is unrecognised.

    Args:
        key: The cache key.

    Returns:
        The 64-hex digest, or None when the key does not match the documented shape.
    """
    match = _LOCK_DIGEST.match(key)
    return match.group("digest") if match else None


def select_stale(
    caches: list[dict],
    current: set[str],
    *,
    prefix: str = _DEFAULT_PREFIX,
    grace_days: int = _DEFAULT_GRACE_DAYS,
    ref: str = _DEFAULT_REF,
    now: datetime | None = None,
) -> list[dict]:
    """Return the caches to delete: superseded lock generations, past the grace period.

    A cache is stale only when all four hold, because deletion is irreversible:

    - its key starts with `prefix`, so nothing else is ever a candidate;
    - its key matches the documented shape, so an unrecognised key is KEPT, never deleted
      -- if the shared action changes its key format this does nothing rather than
      something destructive;
    - its lock digest is not one of the current ones;
    - it has not been read for `grace_days`, so a job still running against the previous
      lock does not lose the cache underneath it.

    Args:
        caches: Cache records from the REST API, each with `key`, `ref`,
            `last_accessed_at` and `size_in_bytes`.
        current: The lock digests considered live, from `current_lock_digests`.
        prefix: Only keys starting with this are candidates.
        grace_days: How long a superseded entry is left alone after its last read.
        ref: Only caches on this ref are candidates. Pull-request caches live in their own
            `refs/pull/N/merge` scope and GitHub removes them when the PR closes, so
            deleting them here would only break an open PR.
        now: The clock, for tests.

    Returns:
        The records to delete.

    Raises:
        ValueError: If `current` is empty, which would mark every cache superseded.
    """
    if not current:
        raise ValueError(
            "no current lock digests: every cache would look superseded, so refusing to "
            "select anything for deletion"
        )
    cutoff = (now or datetime.now(UTC)) - timedelta(days=grace_days)
    stale: list[dict] = []
    for cache in candidate_caches(caches, prefix, ref):
        digest = lock_digest_of(cache["key"])
        if digest is None or digest in current:
            continue
        accessed = datetime.fromisoformat(
            cache["last_accessed_at"].replace("Z", "+00:00")
        )
        if accessed < cutoff:
            stale.append(cache)
    return stale


def candidate_caches(
    caches: list[dict], prefix: str = _DEFAULT_PREFIX, ref: str = _DEFAULT_REF
) -> list[dict]:
    """Return the caches this script is willing to consider at all.

    The one place the candidate set is defined, so the selection and the bound on it
    cannot disagree. Everything outside it is invisible to both: `srcbuild-*`, whose
    survival is the point of #1781, and every pull request's own `refs/pull/N/merge`
    scope, which GitHub removes when the PR closes.

    Args:
        caches: Cache records from the REST API.
        prefix: Only keys starting with this are candidates.
        ref: Only caches on this ref are candidates.

    Returns:
        The subset that may be considered for deletion.
    """
    return [c for c in caches if c["key"].startswith(prefix) and c.get("ref") == ref]


def check_blast_radius(
    stale: list[dict], candidates: list[dict], limit: int
) -> str | None:
    """Return why a selection is too large to apply, or None if it is within bounds.

    A runtime bound on an irreversible action. The first version of this script grouped
    keys by the wrong segment and selected 17 of 23 live entries; every unit test it had
    passed, because they all agreed with the same wrong rule. A cap on how much one run
    may delete is the property that fails such a rule in production rather than after the
    fact, and it costs one extra night: a genuine backlog is collected over several runs.

    Args:
        stale: The selection.
        candidates: The caches the selection was drawn from -- `candidate_caches`, NOT the
            whole inventory. Dividing by the inventory would let caches this script never
            touches act as padding: the same six-entry selection was refused against six
            candidates and allowed once six `srcbuild-*` entries sat beside them.
        limit: The most entries one run may delete. Non-positive disables the count rule;
            the proportion rule below still applies.

    Returns:
        A message naming the breach, or None when the selection is within bounds.
    """
    reason = None
    if limit > 0 and len(stale) > limit:
        reason = (
            f"refusing to delete {len(stale)} entries in one run (limit {limit}): a "
            f"selection this large is more likely a rule that reads the key wrongly than a "
            f"real backlog. Re-run with --max-delete raised once the list below looks right."
        )
    elif candidates and len(stale) > len(candidates) // 2:
        reason = (
            f"refusing to delete {len(stale)} of {len(candidates)} candidate entries: over "
            f"half of what this run could delete is the signature of a mis-read key, not a "
            f"backlog"
        )
    return reason


def _gh_json(args: list[str]) -> object:
    """Run a `gh` command and parse its stdout as JSON.

    Args:
        args: Arguments after `gh`.

    Returns:
        The parsed JSON.

    Raises:
        subprocess.CalledProcessError: If `gh` exits non-zero. Its stderr is attached to
            the exception, which the caller reports -- `capture_output` would otherwise
            swallow the only message explaining the failure.
    """
    completed = subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    )
    return json.loads(completed.stdout)


def list_caches(repo: str) -> list[dict]:
    """Return every Actions cache in a repository, following pagination.

    `--slurp` is required, not cosmetic: `--paginate` alone prints one JSON object per
    page, so a repository past `per_page` entries yields concatenated objects that
    `json.loads` rejects with "Extra data". Measured on gh 2.104.0 against this repo with
    `per_page=10` -- three pages, `Extra data: line 1 column 3918`. `--slurp` wraps the
    pages in one array instead (gh >= 2.28).

    Args:
        repo: `owner/name`.

    Returns:
        Every cache record across all pages.

    Raises:
        subprocess.CalledProcessError: If `gh` exits non-zero.
    """
    pages = _gh_json(
        ["api", "--paginate", "--slurp", f"repos/{repo}/actions/caches?per_page=100"]
    )
    caches: list[dict] = []
    for page in pages:
        caches.extend(page.get("actions_caches", []))
    return caches


def delete_cache(repo: str, cache_id: int) -> None:
    """Delete one Actions cache by id.

    The id is the only safe handle: one key can name several entries across refs, so
    deleting by key could take out a live cache on another ref.

    Args:
        repo: `owner/name`.
        cache_id: The cache's numeric id.

    Raises:
        subprocess.CalledProcessError: If `gh` exits non-zero.
    """
    subprocess.run(
        ["gh", "api", "-X", "DELETE", f"repos/{repo}/actions/caches/{cache_id}"],
        check=True,
        capture_output=True,
        text=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Report, and optionally delete, the superseded `pixi-*` caches.

    Args:
        argv: Command-line arguments, defaulting to `sys.argv[1:]`.

    Returns:
        0 on success, 1 if any deletion failed. A failed deletion is counted and
        reported, not raised, so one bad entry does not strand the rest.

    Raises:
        OSError: If `--lock` cannot be read.
        ValueError: If the lock yields no digests, from `select_stale`.
        subprocess.CalledProcessError: If listing the caches fails; without an inventory
            there is nothing to decide against.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--lock", type=Path, default=Path("pixi.lock"))
    parser.add_argument("--prefix", default=_DEFAULT_PREFIX)
    parser.add_argument("--grace-days", type=int, default=_DEFAULT_GRACE_DAYS)
    parser.add_argument("--ref", default=_DEFAULT_REF)
    parser.add_argument("--max-delete", type=int, default=_DEFAULT_MAX_DELETE)
    parser.add_argument(
        "--apply", action="store_true", help="actually delete; otherwise dry-run"
    )
    args = parser.parse_args(argv)

    current = current_lock_digests(args.lock)
    caches = list_caches(args.repo)
    stale = select_stale(
        caches,
        current,
        prefix=args.prefix,
        grace_days=args.grace_days,
        ref=args.ref,
    )
    gib = 1024**3
    total = sum(c["size_in_bytes"] for c in caches)
    freed = sum(c["size_in_bytes"] for c in stale)
    print(f"{len(caches)} caches, {total / gib:.2f} GiB total")
    print(f"current {args.prefix}lock generation: {sorted(current)}")
    print(
        f"{len(stale)} superseded {args.prefix}* entries on {args.ref} unread for "
        f"{args.grace_days}d, {freed / gib:.2f} GiB"
    )
    candidates = candidate_caches(caches, args.prefix, args.ref)
    breach = check_blast_radius(stale, candidates, args.max_delete)
    # Reported in both modes, acted on only when applying. The dry run is the review
    # mechanism, so a preview that printed `would delete ...` and `ok` for a selection
    # --apply aborts on would describe a plan that never happens.
    if breach is not None:
        verdict = "ABORTED" if args.apply else "would refuse"
        print(f"{verdict}: {breach}", file=sys.stderr)
    if breach is not None and args.apply:
        for cache in stale:
            print(f"  would have deleted {cache['key']}", file=sys.stderr)
        return 2
    failures = 0
    for cache in stale:
        verb = "deleting" if args.apply else "would delete"
        print(f"  {verb} {cache['key']} ({cache['size_in_bytes'] / gib:.2f} GiB)")
        if not args.apply:
            continue
        try:
            delete_cache(args.repo, cache["id"])
        except subprocess.CalledProcessError as exc:
            # Report and carry on: one cache failing to delete must not strand the rest,
            # and `capture_output` means stderr is the only explanation there is.
            failures += 1
            print(f"    FAILED: {exc.stderr.strip() or exc}", file=sys.stderr)
    if not stale:
        print("nothing superseded -- every entry belongs to a current lock generation")
    if failures:
        summary = f"{failures} deletion(s) failed"
    elif breach is not None:
        # Not "ok": the applying run will abort on this selection, and a dry run that
        # signed off on it would be reporting a plan that never happens.
        summary = "would refuse this selection -- see above"
    else:
        summary = "ok"
    print(summary)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
