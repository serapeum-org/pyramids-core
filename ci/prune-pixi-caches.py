#!/usr/bin/env python3
"""Prune superseded `pixi-*` Actions caches so the `srcbuild-*` ones survive.

GitHub caps a repository at 10 GB of Actions cache and evicts least-recently-used
entries once that is passed. The shared `python-setup/pixi` action keys its cache on the
resolved environment, so every `pixi.lock` change mints a new ~300-500 MiB entry per
platform and nothing ever removes the superseded one. Those entries are touched by every
`tests.yml` run, so LRU keeps them and discards `srcbuild-distfiles-*` and
`srcbuild-glibc-*` instead -- the only caches that are expensive to rebuild, and the ones
that stop a transient upstream 5xx from failing a release wheel build (#1781).

Measured when #1781 was filed: 26 `pixi-*` entries held 9.74 GiB of a 10.32 GiB total and
there were zero `srcbuild-*` entries left, three days after the seeder wrote them.

This keeps the newest `--keep` entries per cache family per ref and deletes the rest. A
family is the key minus its final dash-segment, which for this action's
`pixi-<env-hash><platform>-<lock-hash>` shape groups the per-lock entries of one platform
together. Note there is no separator between the hash and the platform -- a real key reads
`pixi-425631...825bbdlinux-64-c81dcc...` -- and that the env hash is not unique per
platform (`linux-64` and `osx-arm64` currently share one), so the platform segment is what
keeps those two apart. Should the key ever lose its dashes altogether, every key becomes
its own family and `--keep >= 1` deletes nothing: the safe direction.

Dry-run by default; pass `--apply` to delete.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict

_DEFAULT_PREFIX = "pixi-"
_DEFAULT_KEEP = 2


def cache_family(key: str) -> str:
    """Return the grouping key for a cache: everything before its final dash-segment.

    Args:
        key: The cache key, e.g. `pixi-<env-hash>linux-64-<lock-hash>` (the action emits no
            separator between the env hash and the platform).

    Returns:
        The family, e.g. `pixi-<env-hash>linux-64`. A key with no dash is its own family.
    """
    family, _, _ = key.rpartition("-")
    return family or key


def select_stale(
    caches: list[dict], keep: int = _DEFAULT_KEEP, prefix: str = _DEFAULT_PREFIX
) -> list[dict]:
    """Return the caches to delete: all but the newest `keep` of each family and ref.

    Args:
        caches: Cache records as the REST API returns them, each with `id`, `key`, `ref`
            and `last_accessed_at`.
        keep: How many of each family and ref to retain, newest first. Must be >= 1, so
            this can never empty a family.
        prefix: Only caches whose key starts with this are considered; everything else is
            left untouched.

    Returns:
        The records to delete, ordered newest-accessed-first within each family.

    Raises:
        ValueError: If `keep` is less than 1, which would delete a live cache.
    """
    if keep < 1:
        raise ValueError(f"keep must be >= 1 so a family is never emptied, got {keep}")
    families: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for cache in caches:
        if cache["key"].startswith(prefix):
            families[(cache_family(cache["key"]), cache.get("ref", ""))].append(cache)
    stale: list[dict] = []
    for members in families.values():
        members.sort(key=lambda c: c["last_accessed_at"], reverse=True)
        stale.extend(members[keep:])
    return stale


def _gh_json(args: list[str]) -> object:
    """Run a `gh` command and parse its stdout as JSON."""
    completed = subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    )
    return json.loads(completed.stdout)


def list_caches(repo: str) -> list[dict]:
    """Return every Actions cache in a repository, following pagination.

    `--slurp` is required, not cosmetic: `--paginate` alone prints one JSON object per
    page, so a repository past `per_page` entries yields concatenated objects that
    `json.loads` rejects with "Extra data". Measured on gh 2.104.0 against this repo with
    `per_page=10` -- three pages emitted back-to-back on a single line with no newline
    between them, giving `JSONDecodeError: Extra data: line 1 column 3918 (char 3917)`.
    `--slurp` wraps the pages in one array instead (gh >= 2.28). The bug only shows past
    100 caches, which is where pruning matters most.

    Args:
        repo: `owner/name`.

    Returns:
        Every cache record across all pages. Pages without an `actions_caches` key
        contribute nothing, which is how an empty repository reads.

    Raises:
        subprocess.CalledProcessError: If the `gh api` call exits non-zero, e.g. on a
            missing token or a repository the token cannot read.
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
    deleting by key would take out a live cache on another ref.

    Args:
        repo: `owner/name`.
        cache_id: The `id` field of the cache record to remove.

    Raises:
        subprocess.CalledProcessError: If the DELETE exits non-zero, e.g. when the token
            lacks `actions: write` or the cache was already evicted.
    """
    subprocess.run(
        ["gh", "api", "-X", "DELETE", f"repos/{repo}/actions/caches/{cache_id}"],
        check=True,
        capture_output=True,
        text=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Prune superseded caches and report what was kept and removed.

    Deletes nothing unless `--apply` is passed; the default run prints the selection it
    would have deleted.

    Args:
        argv: Command-line arguments to parse. `None` reads `sys.argv[1:]`.

    Returns:
        The process exit code. Always 0 -- a failure surfaces as the exception from the
        underlying `gh` call rather than as a status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--keep", type=int, default=_DEFAULT_KEEP)
    parser.add_argument("--prefix", default=_DEFAULT_PREFIX)
    parser.add_argument(
        "--apply", action="store_true", help="actually delete; otherwise dry-run"
    )
    args = parser.parse_args(argv)

    caches = list_caches(args.repo)
    stale = select_stale(caches, keep=args.keep, prefix=args.prefix)
    total = sum(c["size_in_bytes"] for c in caches)
    freed = sum(c["size_in_bytes"] for c in stale)
    gib = 1024**3
    print(f"{len(caches)} caches, {total / gib:.2f} GiB total")
    print(
        f"{len(stale)} superseded {args.prefix}* entries, {freed / gib:.2f} GiB "
        f"(keeping the newest {args.keep} per family per ref)"
    )
    for cache in stale:
        print(f"  {'delete' if args.apply else 'would delete'} {cache['key'][:72]}")
        if args.apply:
            delete_cache(args.repo, cache["id"])
    print(f"after: {(total - freed) / gib:.2f} GiB" if args.apply else "dry run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
