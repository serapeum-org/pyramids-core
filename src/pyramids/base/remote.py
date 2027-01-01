"""Cloud I/O primitives: URL-scheme -> GDAL /vsi* rewriting + credentials.

Two concerns live in this module:

1. :func:`_to_vsi` and :func:`is_remote` — transparently rewrite
   user-facing URLs (`s3://`, `gs://`, `az://`, `abfs://`, `abfss://`,
   `http`, `https`, `file`) into GDAL's virtual filesystem
   syntax (`/vsis3/`, `/vsigs/`, `/vsiaz/`, `/vsiadls/`, `/vsicurl/`).
   Called from :func:`pyramids._io._parse_path` so every file-open
   path in the package benefits without explicit wiring.

   **The handler tables and the invariant that relates them.** Four
   tables classify a path, and they answer different questions — they
   are not copies of one list:

   * :data:`_VSI_PREFIXES` — "is this a VSI path at all?" The handlers
     pyramids recognises, including the in-memory and archive ones. GDAL
     ships more (`/vsisparse/`, `/vsicrypt/`, …); a path using one of
     those is not rewritten and is treated as local. Drives
     :func:`is_remote`.
   * :data:`_NETWORK_VSI_PREFIXES` — "does reading this touch the
     network?" A strict subset of the above: archives and `/vsimem/`
     are local. Drives :func:`is_network_backed`, and therefore the
     credential reasoning.
   * :data:`_CLOUD_VSI_PREFIXES` — "may this chain an archive?" Anything
     fetched over the network can hold a zip or tar worth reading into,
     so this is the network set minus the variants whose remainder is an
     option list or a stream rather than path structure (`/vsicurl?` and
     the `_streaming` twins): an archive marker found there cannot be
     trusted.
   * :data:`URL_SCHEMES` — "can a user name this with a URL?" Only the
     handlers with an established scheme; a handler may be readable
     through its `/vsi*` form without appearing here.

   Adding a handler means deciding its place in all four. The invariant
   the tests enforce is `cloud ⊆ network ⊆ vsi`, with the network set
   never containing a purely local handler (`/vsimem/`, the archives).

2. :class:`CloudConfig` — a context manager that sets AWS / GS / Azure
   credential config options for the duration of a `with` block. Environment
   variables are honored by default; `CloudConfig` is only needed
   when you want to override credentials in code.
"""

from __future__ import annotations

import http.client
import logging
import os
import re
import threading
import urllib.error
import urllib.request
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import ParseResult, urlparse

from osgeo import gdal

logger = logging.getLogger(__name__)

# GDAL cloud and archive VSI prefixes, named once and reused across the maps
# and the scheme/prefix logic below to avoid duplicating the literals (S1192).
_VSICURL = "/vsicurl/"
_VSIS3 = "/vsis3/"
_VSIGS = "/vsigs/"
_VSIAZ = "/vsiaz/"
_VSIADLS = "/vsiadls/"
_VSIZIP = "/vsizip/"
_VSITAR = "/vsitar/"
_VSIGZIP = "/vsigzip/"


# Handlers addressed as `<prefix><bucket>/<key>`. Everything after the prefix
# is path-like, so an archive marker can be searched for directly.
_OBJECT_STORE_VSI_PREFIXES: tuple[str, ...] = (
    _VSIS3,
    _VSIGS,
    _VSIAZ,
    _VSIADLS,
    "/vsioss/",
    "/vsiswift/",
)

# Handlers that embed a full URL after the prefix (`/vsihdfs/hdfs://host/path`,
# `/vsiwebhdfs/http://host:port/webhdfs/v1/path`, `/vsicurl/https://host/path`).
# Their hostname and query string must be stripped before an archive marker is
# searched for, or a host like `data.gz` false-triggers the chaining.
_URL_EMBEDDING_VSI_PREFIXES: tuple[str, ...] = (
    _VSICURL,
    "/vsihdfs/",
    "/vsiwebhdfs/",
)

# "May this path chain an archive?" — the network handlers whose path component
# is trustworthy structure, since anything read over the network can hold a zip
# or tar. The variants that carry options or stream (`/vsicurl?...`, and the
# `_streaming` twins) are deliberately absent: their remainder is a query string
# or an option list rather than a path, so an archive marker found there cannot
# be trusted. So this is a strict subset of _NETWORK_VSI_PREFIXES, not its equal.
_CLOUD_VSI_PREFIXES: tuple[str, ...] = (
    _OBJECT_STORE_VSI_PREFIXES + _URL_EMBEDDING_VSI_PREFIXES
)

# Map archive extensions to GDAL's matching VSI prefix. Ordered longest-
# first so the regex alternation prefers `.tar.gz` over `.gz` — see
# _ARCHIVE_MARKER_RE below.
_ARCHIVE_EXT_TO_VSI: dict[str, str] = {
    "tar.gz": _VSITAR,
    "tgz": _VSITAR,
    "zip": _VSIZIP,
    "tar": _VSITAR,
    "gz": _VSIGZIP,
}

# The one alternation every archive-extension matcher is built from, derived
# from `_ARCHIVE_EXT_TO_VSI` so a newly supported extension is declared in
# exactly one place. The map's insertion order is longest-first, which the
# alternation relies on so `.tar.gz` wins over `.gz` instead of the result
# depending on which branch is tried first.
_ARCHIVE_EXT_ALTERNATION = "|".join(re.escape(ext) for ext in _ARCHIVE_EXT_TO_VSI)

# Match `.<ext>/` where `<ext>` is an archive extension and the match is
# followed by `/` (lookahead). The leading literal `.` anchors the match to a
# file-extension boundary so hostnames that happen to include the token
# (`host.gz/...`) are matched only when they also look like a path
# archive segment — see `_extract_archive_search_region` which
# strips the hostname before this regex is applied.
_ARCHIVE_MARKER_RE = re.compile(rf"\.({_ARCHIVE_EXT_ALTERNATION})(?=/)", re.IGNORECASE)

# Like `_ARCHIVE_MARKER_RE`, but it also matches an archive that *ends* the
# path (no member selected, as a local `read_file("bundle.tgz")` passes) and it
# tolerates a Windows separator. The lookahead is what makes the match
# segment-anchored: the extension must close a path segment, so an ordinary
# directory named `data.zip.d` is not mistaken for a zip (#1951). It stays a
# search rather than a suffix test because the documented member form puts the
# archive extension mid-path (`bundle.zip/internal.asc`).
_ARCHIVE_SEGMENT_RE = re.compile(
    rf"\.({_ARCHIVE_EXT_ALTERNATION})(?=[/\\]|$)", re.IGNORECASE
)


URL_SCHEMES: dict[str, str] = {
    "s3": _VSIS3,
    "gs": _VSIGS,
    "gcs": _VSIGS,
    "az": _VSIAZ,
    "abfs": _VSIADLS,
    "abfss": _VSIADLS,
    "http": _VSICURL,
    "https": _VSICURL,
    "file": "",
}
"""Map URL scheme to GDAL VSI prefix. Empty string means strip-and-use.

`az://` is Azure Blob (`/vsiaz/`). `abfs://` and `abfss://` are Data Lake
Storage Gen2 (`/vsiadls/`), matching what those schemes mean everywhere else in
the Azure and Hadoop ecosystems — `abfs` is the Azure Blob **File System**
driver, which is Gen2, not Blob. Reach a flat Blob account with `az://`.

Only spellings that exist in the wider ecosystem are listed. There is no
`adls://` scheme: the registered Azure Data Lake name is `adl://` (Gen1, which
GDAL does not handle), and inventing a near-identical `adls://` would both
collide visually with it and fail in the fsspec-backed readers, which resolve
the scheme themselves rather than going through this map.
"""

# Schemes addressed as `<scheme>://<bucket>/<key>`; the rest of URL_SCHEMES is
# handled by dedicated branches in `_to_vsi` (`http(s)` keeps its full URL,
# `file` strips to a local path). Derived rather than repeated so a new scheme
# cannot be added to the map and silently fall through to "unrecognised".
_BUCKET_URL_SCHEMES: frozenset[str] = frozenset(
    scheme
    for scheme, prefix in URL_SCHEMES.items()
    if prefix in _OBJECT_STORE_VSI_PREFIXES
)

# The Gen2 schemes take a `<filesystem>@<account>.dfs.core.windows.net` authority
# rather than a bare container, so they are rewritten by `_gen2_filesystem`.
_GEN2_URL_SCHEMES: frozenset[str] = frozenset(
    scheme for scheme, prefix in URL_SCHEMES.items() if prefix == _VSIADLS
)

# OPeNDAP / THREDDS scheme. Not in URL_SCHEMES because it maps to a NETCDF:
# connection string (GDAL's DAP-capable netCDF driver), not a /vsi* prefix.
_DODS_SCHEME = "dods"


# The `_streaming` twin GDAL registers for each object store. They read the same
# services over the same credentials, so every classification that applies to the
# non-streaming form applies here too; only archive chaining stays out, for the
# reason given on _CLOUD_VSI_PREFIXES.
_STREAMING_VSI_PREFIXES: tuple[str, ...] = (
    "/vsis3_streaming/",
    "/vsigs_streaming/",
    "/vsiaz_streaming/",
    "/vsioss_streaming/",
    "/vsiswift_streaming/",
    "/vsicurl_streaming/",
)


# Deduplicated while preserving order: the object-store, URL-embedding and
# streaming groups already name most of these, and repeating one made
# `_VSI_PREFIXES` -- and every table derived from it -- carry it twice.
_VSI_PREFIXES: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *_OBJECT_STORE_VSI_PREFIXES,
            *_URL_EMBEDDING_VSI_PREFIXES,
            *_STREAMING_VSI_PREFIXES,
            # GDAL's query-string form, `/vsicurl?[option=value&]*url=<encoded>`,
            # carrying per-source options in the path itself. It has no trailing
            # slash, so the `/vsicurl/` entry does not match it.
            "/vsicurl?",
            "/vsimem/",
            _VSIZIP,
            _VSIGZIP,
            _VSITAR,
        )
    )
)


# Matches a resolved GDAL `/vsi*` handler wherever GDAL accepts one: at the start of the string, an
# opening quote, or after a *driver scheme* -- a token of two or more name characters before the
# colon (`NETCDF:`, `SENTINEL2_L2A:`). Requiring >=2 characters excludes a Windows drive letter
# (`C:`), so `C:/vsizip/a.zip` or an ordinary `vsi<x>` directory is not mistaken for one. The
# handler name is `[a-z0-9_]+` (lowercase only, so a `VSI`-named directory never matches) and is
# never enumerated, so every `/vsi*` GDAL grows is covered, not only the object-store subset
# `is_remote` lists.
_VSI_PATH_RE = re.compile(r'(?:^|"|[A-Za-z]\w+:)/vsi[a-z0-9_]+/')


def is_vsi(path: str) -> bool:
    """True if `path` is a resolved GDAL virtual-filesystem (`/vsi*`) path.

    The one predicate for "does GDAL own this path, so it must not be stat-ed on the local
    filesystem?". Unlike the object-store prefixes :func:`is_remote` enumerates, this recognises
    *every* `/vsi*` handler -- the local archive and subfile ones (`/vsizip/`, `/vsisubfile/`,
    `/vsi7z/`, ...) and `/vsicrypt/` as well as the object stores -- and matches it whether it leads
    the string, sits inside a quote, or follows a `DRIVER:` connection-string prefix.

    Args:
        path: A string path or URL.

    Returns:
        `True` for any resolved `/vsi*` path, bare or embedded in a driver connection string;
        `False` for a plain local path, a Windows drive-letter path, or a remote URL carrying no
        `/vsi*` handler.

    Examples:
        - Every `/vsi*` handler is virtual, local archives and object stores alike:
            ```python
            >>> is_vsi("/vsizip/a.zip/inner.tif")
            True
            >>> is_vsi("/vsisubfile/0_100,file.bin")
            True
            >>> is_vsi("/vsis3/bucket/key.tif")
            True

            ```
        - So is one embedded in a driver connection string:
            ```python
            >>> is_vsi('NETCDF:"/vsizip/a.zip/x.nc"')
            True

            ```
        - A plain path, a drive letter, or `/vsi` not at a boundary is not virtual:
            ```python
            >>> is_vsi("/home/user/data.tif")
            False
            >>> is_vsi("C:/vsizip/a.zip")
            False
            >>> is_vsi("/home/vsizip/x.tif")
            False

            ```
    """
    return bool(_VSI_PATH_RE.search(path))


def is_remote(path: str) -> bool:
    """True if `path` is a URL with a recognized scheme or a `/vsi*` path.

    Windows drive-letter paths (`C:/foo`) are *not* treated as remote
    even though :func:`urllib.parse.urlparse` reports a scheme — the
    check requires the scheme length to exceed 1.

    Args:
        path: A string path or URL.

    Returns:
        `True` for `s3://`, `gs://`, `gcs://`, `az://`, `abfs://`, `abfss://`,
        `http(s)://`, `file://`, and any `/vsi*` path. `False`
        for local POSIX or Windows paths (including drive-letter form)
        and for compressed-archive paths that don't start with `/vsi`.

    Examples:
        - Cloud URL schemes are recognized as remote:
            ```python
            >>> is_remote("s3://bucket/key.tif")
            True
            >>> is_remote("gs://bucket/key.tif")
            True
            >>> is_remote("dods://test.opendap.org/data.nc")  # OPeNDAP / THREDDS
            True

            ```
        - Already-rewritten VSI paths are also remote:
            ```python
            >>> is_remote("/vsicurl/https://foo/x.tif")
            True
            >>> is_remote("/vsimem/temp.tif")
            True

            ```
        - So is GDAL's query-string form, which carries per-source options:
            ```python
            >>> is_remote("/vsicurl?empty_dir=yes&url=https%3A%2F%2Ffoo%2Fx.tif")
            True

            ```
        - Local POSIX and Windows-drive paths are not remote:
            ```python
            >>> is_remote("/home/user/data.tif")
            False
            >>> is_remote("C:/data/x.tif")
            False

            ```
    """
    result: bool
    if path.startswith(_VSI_PREFIXES) or is_vsi(path):
        # `is_vsi` covers every resolved `/vsi*` handler (including the archive and subfile ones the
        # enumerated tuple omits) and a driver connection string embedding one; `_VSI_PREFIXES` adds
        # the query form `/vsicurl?...`, which has no trailing slash and so is not matched by the
        # `/vsi.../` regex.
        result = True
    else:
        scheme = urlparse(path).scheme.lower()
        result = (scheme in URL_SCHEMES or scheme == _DODS_SCHEME) and len(scheme) > 1
    return result


# Everything in _VSI_PREFIXES except the handlers that read no network: the
# archives and the in-memory filesystem. Derived rather than repeated, so a new
# handler cannot be remote but not network-backed by omission (#918).
_ARCHIVE_VSI_PREFIXES: tuple[str, ...] = (_VSIZIP, _VSIGZIP, _VSITAR)
_LOCAL_VSI_PREFIXES: tuple[str, ...] = ("/vsimem/", *_ARCHIVE_VSI_PREFIXES)

_NETWORK_VSI_PREFIXES: tuple[str, ...] = tuple(
    prefix for prefix in _VSI_PREFIXES if prefix not in _LOCAL_VSI_PREFIXES
)


def is_network_backed(path: str) -> bool:
    """True if reading `path` crosses the network, so credentials may matter.

    Narrower than :func:`is_remote`, which answers "is this a URL or one of the
    `/vsi*` prefixes it lists" and therefore also covers the purely local virtual
    filesystems — `/vsimem/`, `/vsizip/`, `/vsigzip/`, `/vsitar/` — and `file://`,
    a URL that names a local path. None of those ever authenticate, so a caller
    reasoning about credentials wants this predicate instead.

    Args:
        path: A string path or URL.

    Returns:
        `True` for the cloud URL schemes — `s3://`, `gs://`, `az://`, `abfs://`,
        `abfss://`,
        `http(s)://`, `dods://` — and for the network `/vsi*` handlers: `/vsis3/`,
        `/vsigs/`, `/vsiaz/`, `/vsicurl/` and its query-string form,
        `/vsicurl_streaming/`, `/vsioss/`, `/vsiswift/`, `/vsihdfs/`,
        `/vsiwebhdfs/`. `False` for local paths, for `file://`, and for the local
        virtual filesystems.

    Examples:
        - Network-backed sources:
            ```python
            >>> is_network_backed("/vsicurl/https://foo/x.tif")
            True
            >>> is_network_backed("s3://bucket/key.tif")
            True

            ```
        - Local virtual filesystems and `file://` are not network-backed:
            ```python
            >>> is_network_backed("/vsimem/temp.tif")
            False
            >>> is_network_backed("/vsizip/local.zip/x.tif")
            False
            >>> is_network_backed("file:///data/x.tif")
            False
            >>> is_network_backed("/data/x.tif")
            False

            ```
    """
    # An archive chain wraps the real handler: `/vsizip//vsicurl/https://...`
    # is read over the network, and `_to_vsi` builds exactly that shape from a
    # `https://host/a.zip/x.tif` URL. Look past the archive prefixes first, or
    # every chained remote path classifies as local.
    unwrapped = path
    while unwrapped.startswith(_ARCHIVE_VSI_PREFIXES):
        for prefix in _ARCHIVE_VSI_PREFIXES:
            if unwrapped.startswith(prefix):
                unwrapped = unwrapped[len(prefix) :]
                break
    network: bool
    if unwrapped.startswith(_NETWORK_VSI_PREFIXES):
        network = True
    else:
        scheme = urlparse(path).scheme.lower()
        # `file://` is in URL_SCHEMES but names a local path, so it never needs
        # credentials -- the one scheme in that map that does not cross the network.
        network = (
            (scheme in URL_SCHEMES or scheme == _DODS_SCHEME)
            and scheme != "file"
            and len(scheme) > 1
        )
    return network


# Per-process cache of resolved S3 bucket regions (None caches a failed probe so
# a single offline/blocked attempt is not retried on every open of the bucket).
# Intentionally lock-free: two threads racing the first probe of the same bucket
# may both issue a HEAD, but the writes are idempotent (same region) and dict
# insertion is atomic under the GIL, so the only cost is one redundant request.
# A lock here would have to wrap the network call and would needlessly serialise
# probes of *different* buckets.
_S3_REGION_CACHE: dict[str, str | None] = {}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """A ``urllib`` redirect handler that never follows redirects.

    Used by :func:`resolve_s3_region` so an S3 ``PermanentRedirect`` (HTTP 301)
    is raised as an :class:`urllib.error.HTTPError` we can read the
    ``x-amz-bucket-region`` header off, instead of being silently followed (or
    looping) by the default handler.
    """

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        """Refuse to build a redirected request.

        Args:
            *args: The positional arguments urllib passes (``req``, ``fp``,
                ``code``, ``msg``, ``headers``, ``newurl``); all ignored.
            **kwargs: Ignored.

        Returns:
            None: signals urllib to raise :class:`urllib.error.HTTPError` for the
            3xx response rather than following its ``Location`` header.
        """
        return None


def resolve_s3_region(bucket: str, *, timeout: float = 5.0) -> str | None:
    """Resolve an S3 bucket's home region via a single anonymous HEAD probe.

    GDAL's ``/vsis3`` skips region auto-resolution under ``AWS_NO_SIGN_REQUEST``
    (anonymous reads), so a bucket outside ``us-east-1`` answers an open with an
    unfollowed ``PermanentRedirect`` (HTTP 301). S3 returns the bucket's region
    in the ``x-amz-bucket-region`` response header on **any** request to the
    bucket — including the 301 / 403 returned without credentials — so one
    anonymous HEAD recovers it. The caller can then pin it as ``AWS_REGION``
    before the open and avoid the redirect (see issue #535). Results are cached
    per bucket for the life of the process; a failed probe caches ``None`` so it
    is not retried on every open.

    Args:
        bucket: The S3 bucket name (no scheme, no key).
        timeout: Per-request timeout in seconds. Bounds the worst-case latency
            this adds to the *first* anonymous open of a bucket (the result is
            cached thereafter); keep it small so a slow/unreachable endpoint
            does not stall the open.

    Returns:
        The region string (e.g. ``"eu-central-1"``), or ``None`` when the probe
        could not determine it (offline, blocked, or no region header present).

    Examples:
        - Resolve a public bucket's region (needs network — skipped in doctests):
            ```python
            >>> from pyramids.base.remote import resolve_s3_region  # doctest: +SKIP
            >>> resolve_s3_region("noaa-nwm-retrospective-3-0-pds")  # doctest: +SKIP
            'eu-central-1'

            ```

    See Also:
        - :class:`CloudConfig`: pass the resolved region as ``aws_region`` to pin
          ``AWS_REGION`` for a GDAL open.
        - :meth:`pyramids.netcdf.LabeledDataset.read_file`: the primary caller,
          which auto-resolves the region for anonymous ``s3://`` stores.
    """
    if bucket not in _S3_REGION_CACHE:
        region = None
        # Path-style global endpoint (`s3.amazonaws.com/<bucket>`) rather than the
        # virtual-hosted host (`<bucket>.s3.amazonaws.com`): the latter's TLS cert
        # (`*.s3.amazonaws.com`) does not match a dot-containing bucket name, which
        # would fail the handshake for exactly those buckets. The global endpoint
        # still returns `x-amz-bucket-region` on its redirect.
        try:
            request = urllib.request.Request(
                f"https://s3.amazonaws.com/{bucket}", method="HEAD"
            )
        except ValueError:
            # A malformed bucket string can make Request() reject the URL; treat it
            # as "region unknown" so this helper never raises for the caller.
            request = None
        if request is not None:
            opener = urllib.request.build_opener(_NoRedirectHandler)
            try:
                with opener.open(request, timeout=timeout) as response:
                    region = response.headers.get("x-amz-bucket-region")
            except urllib.error.HTTPError as exc:
                region = exc.headers.get("x-amz-bucket-region") if exc.headers else None
            except (OSError, http.client.HTTPException):
                # urllib.error.URLError and ssl.SSLError derive from OSError;
                # http.client raises HTTPException (e.g. BadStatusLine) for a
                # malformed response, which is not an OSError. Catch both so the
                # probe honours its never-raises contract for the caller.
                region = None
        _S3_REGION_CACHE[bucket] = region
    return _S3_REGION_CACHE[bucket]


def _to_vsi(path: str) -> str:
    """Rewrite URL-scheme paths to GDAL `/vsi*` form; idempotent.

    Rules:

    =========================== ====================================
    Input Output
    =========================== ====================================
    `s3://bucket/key`           `/vsis3/bucket/key`
    `gs://bucket/key`           `/vsigs/bucket/key`
    `az://container/blob`       `/vsiaz/container/blob`
    `abfs://container/blob`     `/vsiadls/container/blob`
    `abfss://container/blob`    `/vsiadls/container/blob`
    `https://host/path.tif`     `/vsicurl/https://host/path.tif`
    `http://host/path.tif`      `/vsicurl/http://host/path.tif`
    `file:///C:/path/x.tif`     `C:/path/x.tif` (Windows)
    `file:///srv/x.tif`         `/srv/x.tif` (POSIX)
    `/vsis3/...                 ` unchanged (already VSI)
    `C:/data/x.tif`             unchanged (Windows local)
    `/local/path`               unchanged (POSIX local)
    =========================== ====================================

    Query strings on `http(s)://` URLs (presigned S3/GCS URLs) are
    preserved — the whole URL including `?sig=...` is appended to
    `/vsicurl/`.

    Args:
        path: Local path, URL, or already-VSI path.

    Returns:
        The VSI-rewritten path if a rewrite applies; otherwise
        `path` unchanged.


    Examples:
        - Cloud-object-store URLs get the matching /vsi prefix:
            ```python
            >>> _to_vsi("s3://bucket/scene.tif")
            '/vsis3/bucket/scene.tif'
            >>> _to_vsi("gs://bucket/a/b/c.tif")
            '/vsigs/bucket/a/b/c.tif'

            ```
        - HTTP(S) URLs are wrapped in /vsicurl/ with the full URL intact:
            ```python
            >>> _to_vsi("https://example.com/scene.tif")
            '/vsicurl/https://example.com/scene.tif'

            ```
        - OPeNDAP / THREDDS `dods://` URLs route to GDAL's netCDF driver
          (libnetcdf speaks DAP) instead of `/vsicurl/`:
            ```python
            >>> _to_vsi("dods://test.opendap.org/data/coads.nc")
            'NETCDF:"https://test.opendap.org/data/coads.nc"'

            ```
        - Already-VSI and plain local paths pass through unchanged:
            ```python
            >>> _to_vsi("/vsis3/bucket/x.tif")
            '/vsis3/bucket/x.tif'
            >>> _to_vsi("C:/data/x.tif")
            'C:/data/x.tif'

            ```
    """
    if path.startswith(_VSI_PREFIXES):
        # Already VSI, so there is no scheme to rewrite -- but archive chaining
        # still applies. `/vsioss/`, `/vsiswift/`, `/vsihdfs/` and `/vsiwebhdfs/`
        # have no URL scheme at all, so the raw form is the ONLY way to name
        # them; returning here made their chaining unreachable. Idempotent: an
        # already-chained path starts with an archive prefix, which
        # `_chain_archive_vsi` does not act on.
        return _chain_archive_vsi(path)
    parsed = urlparse(path)
    scheme = parsed.scheme.lower()
    new_path = _chain_archive_vsi(_scheme_to_vsi(parsed, scheme, path))
    if new_path != path:
        # N2: downgraded from info to debug — a DatasetCollection of thousands of
        # files fires this once per chunk read and floods the stream. Re-enable with
        # `logging.getLogger("pyramids.base.remote").setLevel(logging.DEBUG)`.
        logger.debug("cloud path rewritten: %r -> %r", path, new_path)
    return new_path


def _scheme_to_vsi(parsed: ParseResult, scheme: str, path: str) -> str:
    """Rewrite one URL scheme to its GDAL `/vsi*` (or `NETCDF:`) form.

    Split out of :func:`_to_vsi` to keep that function within the
    cognitive-complexity budget. `parsed` is the :func:`urllib.parse.urlparse`
    result for `path`; `scheme` is its lower-cased scheme.
    """
    if scheme == _DODS_SCHEME:
        # OPeNDAP / THREDDS: libnetcdf speaks DAP, so route the DAP URL to GDAL's
        # netCDF driver rather than /vsicurl/ (which would byte-range a DAP endpoint
        # and fail). dods://host/path -> NETCDF:"https://host/path" (query/fragment
        # preserved). dods:// assumes https; an http-only DAP server is reached by
        # passing the GDAL form directly, e.g.
        # NetCDFBase.read_file('NETCDF:"http://host/path"'), which passes through here.
        remainder = path[len(scheme) + 1 :].lstrip("/")  # after "dods:" / "dods://"
        return f'NETCDF:"https://{remainder}"'
    if scheme not in URL_SCHEMES or len(scheme) <= 1:
        return path
    if scheme in _GEN2_URL_SCHEMES:
        return f"{URL_SCHEMES[scheme]}{_gen2_filesystem(parsed, path)}/{parsed.path.lstrip('/')}"
    if scheme in _BUCKET_URL_SCHEMES:
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        return f"{URL_SCHEMES[scheme]}{bucket}/{key}"
    if scheme in {"http", "https"}:
        return f"{_VSICURL}{path}"
    if scheme == "file":
        local = parsed.path
        # Windows file URIs: file:///C:/path -> /C:/path -> C:/path
        if local.startswith("/") and len(local) > 2 and local[2] == ":":
            local = local[1:]
        return local
    return path  # pragma: no cover — all schemes above covered


# GDAL-only spellings mapped to the equivalent fsspec protocol. The Parquet
# readers hand a remote URL straight to geopandas/fsspec, which resolves the
# scheme itself -- and fsspec registers `abfs` but not `abfss`, so the TLS
# spelling would die as an unknown protocol there while working for GDAL.
_FSSPEC_SCHEME_ALIASES: dict[str, str] = {"abfss": "abfs"}


def to_fsspec_url(path: str) -> str:
    """Rewrite a URL to a scheme fsspec recognises, leaving others untouched.

    GDAL and fsspec accept overlapping but not identical scheme spellings. A path
    handed to the Parquet readers goes to fsspec, not GDAL, so a GDAL-only
    spelling has to be normalised first.

    Args:
        path: A URL or local path.

    Returns:
        str: The same path with a GDAL-only scheme swapped for its fsspec
        equivalent; unchanged when the scheme is already known or absent.

    Examples:
        - The TLS spelling of ABFS becomes the one fsspec registers:
            ```python
            >>> from pyramids.base.remote import to_fsspec_url
            >>> to_fsspec_url("abfss://fs/part.parquet")
            'abfs://fs/part.parquet'

            ```
        - Anything else is returned as-is:
            ```python
            >>> from pyramids.base.remote import to_fsspec_url
            >>> to_fsspec_url("s3://bucket/part.parquet")
            's3://bucket/part.parquet'

            ```
    """
    scheme, separator, remainder = path.partition("://")
    alias = _FSSPEC_SCHEME_ALIASES.get(scheme.lower())
    return f"{alias}{separator}{remainder}" if separator and alias else path


def _configured_azure_account() -> str:
    """The Azure storage account GDAL will use, or ``""`` when none is set.

    GDAL accepts the account either directly as `AZURE_STORAGE_ACCOUNT` or
    embedded in `AZURE_STORAGE_CONNECTION_STRING` as `AccountName=`. Reading only
    the first refuses a setup that is perfectly valid for `/vsiadls/`.

    Returns:
        str: The configured account name, lower-cased, or ``""`` when unset.
    """
    account = gdal.GetConfigOption("AZURE_STORAGE_ACCOUNT") or ""
    if not account:
        connection = gdal.GetConfigOption("AZURE_STORAGE_CONNECTION_STRING") or ""
        for part in connection.split(";"):
            key, separator, value = part.partition("=")
            if separator and key.strip().lower() == "accountname":
                account = value.strip()
                break
    return account.lower()


def _gen2_filesystem(parsed: ParseResult, path: str) -> str:
    """Filesystem (container) name from an ABFS(S) authority.

    The canonical ABFS URI in the Azure, Hadoop, Spark and Databricks world is
    `abfss://<filesystem>@<account>.dfs.core.windows.net/<path>`, so the
    authority is not a bare container name. Taking it verbatim yields a
    URL-encoded nonsense container on whatever account GDAL is configured with.

    The rewrite is deterministic: the same URL always produces the same `/vsi*`
    path, whether or not credentials are configured and whether or not a
    :class:`CloudConfig` block is active. The account cannot be carried in the
    path — GDAL reads it from configuration — so when the URL names one that
    disagrees with the configured account, that is a genuine conflict and warns.
    It does not raise: this runs on every open, and a warning surfaces the
    problem (including as an error under `-W error`) without turning a
    path-rewriting helper into a failure point.

    Args:
        parsed: The parsed URL.
        path: The original path, for the warning message.

    Returns:
        str: The filesystem name to use as the `/vsiadls/` container.

    Warns:
        UserWarning: The URI names a storage account that differs from the
            configured `AZURE_STORAGE_ACCOUNT` (or the `AccountName=` inside
            `AZURE_STORAGE_CONNECTION_STRING`), so the read would silently go to
            a different account than the URL asks for.
    """
    authority = parsed.netloc
    if "@" not in authority:
        return authority
    filesystem, _, host = authority.partition("@")
    account = host.split(".", 1)[0].lower()
    configured = _configured_azure_account()
    if configured and account and configured != account:
        warnings.warn(
            f"{path!r} names storage account {account!r}, but GDAL is configured "
            f"for {configured!r} and takes the account from configuration rather "
            "than from the URL, so the read will go to "
            f"{configured!r}. Set AZURE_STORAGE_ACCOUNT to match the URL (or use "
            "the bare `abfs://<filesystem>/<path>` form) to remove the ambiguity.",
            UserWarning,
            stacklevel=4,
        )
    return filesystem


def _extract_archive_search_region(path: str) -> str | None:
    """Return the portion of `path` to scan for archive markers.

    For `/vsicurl/http(s)://...` paths, returns only the URL's path
    component (stripping the scheme, hostname, and query string) so
    that a hostname like `host.gz` or a query value like
    `?key=archive.tar/...` cannot false-trigger archive detection.

    For the object-store handlers (`/vsis3/`, `/vsigs/`, `/vsiaz/`,
    `/vsiadls/`, `/vsioss/`, `/vsiswift/`) it returns everything after
    the prefix — those have no hostname/query structure, only
    `<bucket>/<key>`. `/vsihdfs/` and `/vsiwebhdfs/` embed a full URL
    like `/vsicurl/` does, so they take the URL-parsing branch.

    Args:
        path: A VSI path that has already been rewritten by
            :func:`_to_vsi`.

    Returns:
        The search region (string) or `None` when `path` is not a
        cloud VSI path eligible for archive chaining.
    """
    result: str | None = None
    embedding = next(
        (p for p in _URL_EMBEDDING_VSI_PREFIXES if path.startswith(p)), None
    )
    if embedding is not None:
        url = path[len(embedding) :]
        # `//` guards against `urlparse` reading a colon in the first path
        # segment as a scheme (`bucket:tag/a.zip/x` would lose `bucket:tag`).
        parsed = urlparse(url if "://" in url else f"//{url}")
        # Only the path component — excludes scheme, hostname, and query. A
        # handler that embeds a URL (`/vsihdfs/hdfs://host/x`) is scanned the
        # same way as `/vsicurl/`, so a host named `data.gz` cannot trigger
        # chaining; an unrecognised inner scheme falls back to the whole
        # remainder, which has no hostname to confuse the search.
        result = parsed.path if parsed.scheme else url
    else:
        store = next(
            (p for p in _OBJECT_STORE_VSI_PREFIXES if path.startswith(p)), None
        )
        if store is not None:
            result = path[len(store) :]
    return result


def _chain_archive_vsi(path: str) -> str:
    """Prepend archive VSI prefix to a cloud/VSI path that points inside an archive.

    Applies to every network handler whose path component is real path
    structure — the object stores plus the URL-embedding handlers — not
    only to `/vsicurl/`.

    Handles the case where a user passes a URL like
    `https://host/archive.tar/inner.tif` — after the initial
    :func:`_to_vsi` rewrite, the path reads
    `/vsicurl/https://host/archive.tar/inner.tif`; GDAL needs this
    to become `/vsitar//vsicurl/https://host/archive.tar/inner.tif`
    to actually read the inner file.

    The marker detection is boundary-anchored (not a plain substring
    search) so the following edge cases are correctly rejected:

    * Hostname ending in `.gz` (e.g. `https://host.gz/file.tif`) —
      the hostname is stripped before the search region is scanned.
    * Query strings that happen to contain `.tar/` (e.g. a presigned
      URL with `?key=archive.tar/inner`) — the query string is
      excluded from the search.
    * Non-archive extensions at a path-segment boundary are ignored
      because the regex requires a literal `.` before the
      extension AND a `/` after it.

    Single-layer only: nested archives like
    `outer.zip/inner.tar/file.tif` are chained with the *outermost*
    archive's VSI prefix only. GDAL's chained-VSI syntax does not
    compose through arbitrary nesting without explicit intermediate
    VSI URLs, so attempting to recurse would usually produce an
    un-openable path. Callers that need nested archives must
    construct the chain by hand.

    Args:
        path: Path that has already been through the initial scheme
            rewrite (or was already in `/vsi*` form).

    Returns:
        Chained VSI path if archive traversal is detected; otherwise
        `path` unchanged.
    """
    if not path.startswith(_CLOUD_VSI_PREFIXES):
        return path

    search_region = _extract_archive_search_region(path)
    if search_region is None:
        return path

    match = _ARCHIVE_MARKER_RE.search(search_region)
    if match is None:
        return path

    ext = match.group(1).lower()
    return f"{_ARCHIVE_EXT_TO_VSI[ext]}{path}"


_CREDENTIAL_OPTION_NAMES = (
    r"header\.[A-Za-z0-9\-_]+",
    "signature",
    "sig",
    "sas",
    "x-amz-security-token",
    "x-amz-signature",
    "x-amz-credential",
    "awsaccesskeyid",
    "x-goog-signature",
    "x-goog-credential",
    "googleaccessid",
    "access_token",
    "id_token",
    "refresh_token",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "accesskey",
    "password",
    "passwd",
    "pwd",
    "secret",
    "credential",
)
"""Option names whose value is a credential, matched case-insensitively."""

_AUTH_SCHEMES = ("Bearer", "Basic", "Digest", "Token", "AWS4-HMAC-SHA256")
"""Auth schemes whose credential follows a space (`Authorization=Bearer <token>`)."""

_CREDENTIAL_VALUE = (
    r"(?:(?:" + "|".join(_AUTH_SCHEMES) + r")\s+[^&\s\"\']*|[^&\s\"\']*)"
)
"""One credential value: a scheme-plus-token pair, else text up to the delimiter."""

_CREDENTIAL_OPTION_RE = re.compile(
    r"(?i)(?<=[?&])(" + "|".join(_CREDENTIAL_OPTION_NAMES) + r")=" + _CREDENTIAL_VALUE
)
"""Matches a credential option inside a `/vsicurl?...` path or a URL query string.

Anchored on a `?`/`&` boundary (a lookbehind, so the delimiter survives the
substitution) rather than a word boundary: `\\b` also matched the tail of an
unrelated name (`my_token=`, `bucket-key=`) and gained nothing in exchange, since
a real option always follows a delimiter."""

_ENCODED_CREDENTIAL_RE = re.compile(
    r"(?i)(%3F|%26)("
    + "|".join(_CREDENTIAL_OPTION_NAMES)
    + r")%3D(?:(?!%26)[^&\s\"'])*"
)
"""Matches the same options in a percent-encoded URL, as in the `url=` of a `/vsicurl?` path."""

# An S3 `versionId` is not a secret, but it only adds noise to a message, so it is dropped (#2015).
# The value stops before a full stop that ends a sentence, because the redactor is given whole
# messages. One pattern takes an option that others follow, with its `&`; the other takes the last
# option, with the delimiter before it.
_VERSION_ID = r"version[_-]?id=(?:[\w.~%+/=-]*[\w~%+/=-])?"
_LEADING_VERSION_ID_RE = re.compile(rf"(?i)(?<=[?&]){_VERSION_ID}&")
_LAST_VERSION_ID_RE = re.compile(rf"(?i)[?&]{_VERSION_ID}")


def redact_credentials(text: str) -> str:
    """Mask credential values in a path, URL or message.

    GDAL's own error text quotes the full source path, and a `/vsicurl?` source carries its
    `header.Authorization` there, so a message like
    `Can't open /vsicurl?header.Authorization=Bearer <token>&url=…` would publish a live token to
    every log handler.

    An option is masked only when it follows a `?` or `&` and has a known credential name, such as
    `sig`, `token` or `X-Amz-Signature`. That includes a URL percent-encoded inside a `/vsicurl?`
    path. A `user:password@` part and an option with any other name are left as they are. An S3
    `versionId` is dropped, because it is only noise in a message; one in an encoded URL stays.

    Args:
        text: The message, path or URL to scrub.

    Returns:
        `text` with each credential value replaced by `<redacted>`. A value that is not a string,
        such as `None`, is returned unchanged.

    Examples:
        - An embedded bearer header is masked, the rest stays readable:
            ```python
            >>> from pyramids.base.remote import redact_credentials
            >>> redact_credentials("Can't open /vsicurl?header.Authorization=Bearer%20t&url=x")
            "Can't open /vsicurl?header.Authorization=<redacted>&url=x"

            ```
        - A SAS-style query parameter is caught too:
            ```python
            >>> redact_credentials("https://h/a.tif?sv=2021&sig=SECRET")
            'https://h/a.tif?sv=2021&sig=<redacted>'

            ```
        - An ordinary message is returned untouched:
            ```python
            >>> redact_credentials("Can't open /vsicurl/https://h/a.tif. Skipping it")
            "Can't open /vsicurl/https://h/a.tif. Skipping it"

            ```
        - A name that merely ends in a credential word is not one:
            ```python
            >>> redact_credentials("https://h/a.tif?my_token=abc")
            'https://h/a.tif?my_token=abc'

            ```
        - An `access_key` is masked, and an S3 `versionId` is dropped:
            ```python
            >>> redact_credentials("https://h/a.tif?access_key=AKIA123&versionId=v9")
            'https://h/a.tif?access_key=<redacted>'

            ```
        - A value that is not a string is returned unchanged:
            ```python
            >>> redact_credentials(None) is None
            True

            ```
    """
    if not isinstance(text, str):
        # Error handlers call this, so it must not raise on `None` or a path object (#2015).
        return text
    masked = _CREDENTIAL_OPTION_RE.sub(r"\1=<redacted>", text)
    masked = _ENCODED_CREDENTIAL_RE.sub(r"\1\2%3D<redacted>", masked)
    masked = _LEADING_VERSION_ID_RE.sub("", masked)
    return _LAST_VERSION_ID_RE.sub("", masked)


# The options every remote-read preset in pyramids shares. A preset that needs more adds to them
# instead of copying them (#2012).
_REMOTE_READ_BASE: dict[str, str] = {
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    # GDAL at least doubles the wait each time. Against a server that keeps answering 503, 5 retries
    # give up after about 25 s and 10 after about 20 minutes. A refused connection is not retried.
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "0.5",
    "VSI_CACHE": "TRUE",
}
# For remote files only: on a local file this option hides its `.aux.xml` and world file.
_REMOTE_READDIR_SKIP: dict[str, str] = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}


def remote_read_preset(readdir: bool = True) -> dict[str, str]:
    """Return the GDAL options pyramids uses for remote raster reads.

    They turn on HTTP/2, parallel and merged range requests, five retries and the VSI cache. COG
    reads and `CloudConfig(vsicurl_tuning=True)` use them unchanged.
    `configure(cloud_defaults=True)` raises the retries to ten.

    Args:
        readdir: Include `GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`, which stops GDAL listing the
            file's directory. Pass `False` when a local file is read under the same options, because
            this one hides that file's `.aux.xml` and world file.

    Returns:
        dict[str, str]: The options, in a new dict on every call.

    Examples:
        - The default options skip the directory listing and allow five retries:
            ```python
            >>> from pyramids.base.remote import remote_read_preset
            >>> preset = remote_read_preset()
            >>> preset["GDAL_HTTP_MAX_RETRY"], preset["GDAL_DISABLE_READDIR_ON_OPEN"]
            ('5', 'EMPTY_DIR')

            ```
        - With `readdir=False`, GDAL still finds the sidecars of a local file:
            ```python
            >>> from pyramids.base.remote import remote_read_preset
            >>> "GDAL_DISABLE_READDIR_ON_OPEN" in remote_read_preset(readdir=False)
            False

            ```
    """
    preset = dict(_REMOTE_READ_BASE)
    if readdir:
        preset.update(_REMOTE_READDIR_SKIP)
    return preset


_VSICURL_FAST_READ_KNOBS: dict[str, str] = remote_read_preset()
"""Fast single-file `/vsicurl/` read preset enabled by `CloudConfig(vsicurl_tuning=True)`."""


def asset_read_env(
    hrefs: str | Sequence[str],
    gdal_env: Mapping[str, str] | None = None,
    *,
    fast_read: bool = True,
) -> dict[str, str]:
    """Return the GDAL options for reading remote assets, for a caller that has to store them.

    Args:
        hrefs: The resolved, already signed href, or every href read under these options.
        gdal_env: The signer's GDAL options. They win over the shared ones.
        fast_read: Add `remote_read_preset()` when any href is remote. Pass `False` for a format
            that may need its sibling files (NetCDF, GRIB) or that pyramids does not read through
            GDAL (Zarr).

    Returns:
        dict[str, str]: The options; empty when there are none to set. A shared option the caller has
        already set in GDAL's configuration is left out, so the caller's value stays in force. When
        any href is local, `GDAL_DISABLE_READDIR_ON_OPEN` is left out as well, even if the signer
        set it, because it would hide that file's `.aux.xml` and world file.

    Examples:
        - The signer's options are added to the shared ones:
            ```python
            >>> from pyramids.base.remote import asset_read_env
            >>> env = asset_read_env("https://h/a.tif", {"AWS_REQUEST_PAYER": "requester"})
            >>> env["AWS_REQUEST_PAYER"], env["GDAL_DISABLE_READDIR_ON_OPEN"]
            ('requester', 'EMPTY_DIR')

            ```
        - A local file in the list keeps its sidecars:
            ```python
            >>> from pyramids.base.remote import asset_read_env
            >>> "GDAL_DISABLE_READDIR_ON_OPEN" in asset_read_env(["https://h/a.tif", "b.tif"])
            False

            ```
        - Local files alone need no options:
            ```python
            >>> from pyramids.base.remote import asset_read_env
            >>> asset_read_env("b.tif")
            {}

            ```
    """
    paths = [hrefs] if isinstance(hrefs, str) else list(hrefs)
    remote = [is_remote(path) for path in paths]
    env = dict(gdal_env or {})
    if fast_read and any(remote):
        # An option the caller set, with `configure()` for example, is already in force.
        shared = {
            key: value
            for key, value in remote_read_preset().items()
            if gdal.GetConfigOption(key) is None
        }
        env = {**shared, **env}
    if not all(remote):
        env.pop("GDAL_DISABLE_READDIR_ON_OPEN", None)
    return env


def asset_read_config(
    hrefs: str | Sequence[str],
    gdal_env: Mapping[str, str] | None = None,
    *,
    fast_read: bool = True,
) -> AbstractContextManager[Any]:
    """Return the context that installs `asset_read_env` around one read.

    Args:
        hrefs: The resolved, already signed href, or every href the read opens.
        gdal_env: The signer's GDAL options, already resolved. Asking a signer twice could refresh a
            token between two halves of one read.
        fast_read: See `asset_read_env`.

    Returns:
        A context manager; it does nothing when there are no options to set.

    Examples:
        - A remote raster is read with the shared options:
            ```python
            >>> from pyramids.base.remote import asset_read_config
            >>> config = asset_read_config("/vsicurl/https://h/a.tif").as_gdal_config()
            >>> config["GDAL_DISABLE_READDIR_ON_OPEN"]
            'EMPTY_DIR'

            ```
        - A remote NetCDF file is read with the signer's options alone:
            ```python
            >>> from pyramids.base.remote import asset_read_config
            >>> env = {"AWS_REQUEST_PAYER": "requester"}
            >>> asset_read_config("s3://b/cube.nc", env, fast_read=False).as_gdal_config()
            {'AWS_REQUEST_PAYER': 'requester'}

            ```
    """
    return cloud_config_from_env(
        asset_read_env(hrefs, gdal_env, fast_read=fast_read), path=hrefs
    )


# Config keys GDAL's object-store handlers read *per path* (via
# `VSIGetPathSpecificOption`), so scoping them to a bucket reaches the VSICurl
# worker threads. An explicit allowlist, not an `AWS_`/`GS_` prefix match: keys
# such as `AWS_PROFILE`, `AWS_CONFIG_FILE`, `AWS_WEB_IDENTITY_TOKEN_FILE` and
# `GOOGLE_APPLICATION_CREDENTIALS` drive credential-provider bootstrap and are
# read through the *global* getter, so path-scoping them would hide them from the
# code that reads them (invisible both ways). Anything not listed here stays
# thread-local, exactly as before.
_PATH_SCOPED_KEYS: frozenset[str] = frozenset(
    {
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_S3_ENDPOINT",
        "AWS_ENDPOINT_URL",
        "AWS_VIRTUAL_HOSTING",
        "AWS_REQUEST_PAYER",
        "AWS_NO_SIGN_REQUEST",
        "AWS_HTTPS",
        "GS_ACCESS_KEY_ID",
        "GS_SECRET_ACCESS_KEY",
        "GS_OAUTH2_REFRESH_TOKEN",
        "GS_NO_SIGN_REQUEST",
        "GS_USER_PROJECT",
        "AZURE_STORAGE_ACCOUNT",
        "AZURE_STORAGE_ACCESS_KEY",
        "AZURE_STORAGE_SAS_TOKEN",
        "AZURE_STORAGE_CONNECTION_STRING",
        "AZURE_NO_SIGN_REQUEST",
        "OSS_ACCESS_KEY_ID",
        "OSS_SECRET_ACCESS_KEY",
        "OSS_ENDPOINT",
        "SWIFT_STORAGE_URL",
        "SWIFT_AUTH_TOKEN",
        "SWIFT_AUTH_V1_URL",
        "SWIFT_USER",
        "SWIFT_KEY",
    }
)


# The subset of `_PATH_SCOPED_KEYS` that decides WHERE an S3 request is addressed
# (which host, path- vs virtual-hosted, which region) rather than WHO it
# authenticates as. When a custom `AWS_S3_ENDPOINT` is in play these are applied
# thread-locally as well as bucket-scoped, because GDAL's bucket region-discovery
# reads the thread-local/process-global getter (`CPLGetConfigOption`), never
# `VSIGetPathSpecificOption`: a bucket-scoped-only endpoint is invisible to it, so
# it probes real AWS, follows the 301 redirect, caches the wrong region, and sends
# every later request there -- a 403 for a bucket whose name also exists on real
# AWS (CDSE `eodata`). Issue #1338. These carry no secret, so the thread-local copy
# leaks no credential; only the routing hint is visible, and only on the entering
# thread for the life of the block.
# The routing keys that name the host itself. A record setting one of these is
# addressing a different store, so it replaces the whole routing set rather than
# layering onto whatever another read left in force.
_ENDPOINT_HOST_KEYS: frozenset[str] = frozenset({"AWS_S3_ENDPOINT", "AWS_ENDPOINT_URL"})

_ENDPOINT_ROUTING_KEYS: frozenset[str] = frozenset(
    {
        "AWS_S3_ENDPOINT",
        "AWS_ENDPOINT_URL",
        "AWS_VIRTUAL_HOSTING",
        "AWS_HTTPS",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
    }
)

# Routing published process-globally, innermost last, each entry holding the dict it
# published. GDAL's bucket region-discovery reads `CPLGetConfigOption`, which checks
# thread-local then process-global and takes no path, so a bucket-scoped or
# thread-local endpoint is invisible to any thread that did not enter the block --
# including GDAL's own warp, translate and decode workers, which then probe real AWS
# and 403 (#1345). Those threads do read the bucket-scoped table -- that is #983's
# mechanism -- but region-discovery asks through the pathless `CPLGetConfigOption`,
# and process-global is the only storage *that* lookup consults.
#
# Guarded by `_PATH_OPTION_LOCK`, the same lock the path table uses, so a save and
# its set are one step and an async exception cannot strand a value with nothing
# tracking it.
_global_routing_stack: list[dict[str, str]] = []

# The true global values displaced by the outermost push, restored when the last
# entry leaves. Captured only at depth 0: deeper, the global already holds a
# block's routing rather than the caller's.
_global_routing_saved: dict[str, str | None] = {}


# A routing key must also be path-scoped, or `__enter__` could never copy it back
# out of `scoped`, silently re-breaking #1338. The invariant is enforced by
# `TestHasCustomS3Endpoint.test_routing_keys_are_a_subset_of_path_scoped_keys`
# (a runtime `assert` here would be stripped under `python -O`).


def _has_custom_s3_endpoint(cfg: dict[str, str]) -> bool:
    """Whether ``cfg`` overrides the S3 endpoint host (not just the real-AWS region).

    Args:
        cfg: The resolved GDAL config mapping from :meth:`CloudConfig.as_gdal_config`.

    Returns:
        True when a non-empty ``AWS_S3_ENDPOINT`` or ``AWS_ENDPOINT_URL`` is set — the
        signal that region-discovery would otherwise reach real AWS.
    """
    return bool(cfg.get("AWS_S3_ENDPOINT") or cfg.get("AWS_ENDPOINT_URL"))


def _routing_global(
    cfg: dict[str, str], read_scoped: bool, defer: bool, prefixes: list[str]
) -> dict[str, str]:
    """The routing keys a read-scoped custom-endpoint block must publish globally.

    GDAL's warp, translate and decode workers read `CPLGetConfigOption`, which checks
    thread-local then process-global and takes no path, so neither the bucket scope nor
    `_routing_thread_local`'s copy reaches them: they probed real AWS and 403'd (#1345).
    Process-global is the only storage they can see.

    Publishing it for the whole of a caller's `with CloudConfig(...)` block was the
    first attempt and it was wrong. GDAL resolves a path-specific option **per key** and
    falls through to the process config for any key a bucket's own scope does not set,
    so a global endpoint re-addressed *every* other store in the process -- including
    one holding an explicit `path=` and its own credentials, whose SigV4-signed request
    then went to the custom-endpoint host. Writing a raster to the caller's own bucket
    inside a block that reads a custom-endpoint store is an ordinary thing to do, and it
    broke.

    So only a **read-scoped** block publishes -- every block the internal helpers
    build, because each wraps one GDAL operation: `ambient_store_config`'s re-scope
    around a fan-out, `RasterBase._cloud_config`'s per-read re-install,
    `signer_cloud_config`, and the `cloud_config_from_env` calls in the STAC, NetCDFBase,
    collection and I/O paths. They last one operation rather than the caller's whole
    block, which is the window the workers actually need. A caller's own
    `CloudConfig(...)` publishes nothing, so the sibling-store write above is
    unaffected.

    This is deliberately **not** keyed on `_defer`. Deferral answers a different
    question -- may this block fill a gap another one left -- and only one construction
    site sets it, so using it as the publish gate left the STAC, signer, lazy-chunk,
    unpickle and collection reads blind.

    A deferring re-scope publishes only into a gap. If a different endpoint is
    already in force for this bucket -- pinned by a deliberate block -- publishing
    would point region-discovery at one host while the credentialed GET used the
    other, which is the disagreement #1338 fixed.

    Args:
        cfg: The resolved GDAL config mapping from `CloudConfig.as_gdal_config`.
        read_scoped: Whether this block wraps a single GDAL operation. Only these
            publish; a caller's own block publishes nothing.
        defer: Whether this is a gap-filling re-scope rather than a deliberate block.
        prefixes: The bucket prefixes this block scopes. Empty -- a local file or a
            `/vsicurl/` asset -- publishes nothing.

    Returns:
        Routing keys to publish process-globally, or `{}`.
    """
    publishable: dict[str, str] = {}
    if read_scoped and prefixes and _has_custom_s3_endpoint(cfg):
        publishable = {key: cfg[key] for key in _ENDPOINT_ROUTING_KEYS if key in cfg}
        if defer and _endpoint_already_pinned(publishable, prefixes):
            publishable = {}
    return publishable


def _endpoint_already_pinned(routing: dict[str, str], prefixes: list[str]) -> bool:
    """Whether a different endpoint host is already in force for these buckets.

    Read from this module's own per-prefix records, not from GDAL. The getters fall
    back to thread-local and process config, so a stale layer elsewhere in the process
    would read as a pin and silently stop every later read from publishing; the records
    only hold what live blocks scoped, and they unwind with those blocks.

    Args:
        routing: The routing keys a deferring block would publish.
        prefixes: The bucket prefixes it scopes.

    Returns:
        True when a live block already scoped one of these buckets to a different host,
        so a gap-filling publication would override rather than fill.
    """
    pinned = False
    for scoped_prefix, options in _scoped_records():
        if scoped_prefix in prefixes:
            for key in _ENDPOINT_HOST_KEYS & routing.keys() & options.keys():
                if options[key] != routing[key]:
                    pinned = True
    return pinned


def _desired_global_routing() -> dict[str, str | None]:
    """The routing values that should be in force: originals under the live stack.

    A record that names its own endpoint host replaces the whole routing set rather
    than layering onto it, the same rule `_CREDENTIAL_FAMILIES` applies to identities.
    Layering per key meant a nested read of a second store, having set its own
    `AWS_S3_ENDPOINT`, still inherited the enclosing read's `AWS_VIRTUAL_HOSTING`,
    `AWS_HTTPS` and `AWS_REGION` -- so it addressed the right host in the wrong style,
    which the documented workaround of "give it an explicit endpoint" did not cure.

    Returns:
        Key to value for every routing key, `None` where it should be unset.
    """
    desired: dict[str, str | None] = dict(_global_routing_saved)
    for active in _global_routing_stack:
        # Unconditional: a record exists only because `_routing_global` saw a custom
        # endpoint, so every one of them carries a host key from
        # `_ENDPOINT_HOST_KEYS`. There is no layering case left to guard for.
        desired = dict.fromkeys(_ENDPOINT_ROUTING_KEYS, None)
        desired.update(_global_routing_saved_for_unset(active))
        desired.update(active)
    return desired


def _global_routing_saved_for_unset(active: dict[str, str]) -> dict[str, str | None]:
    """The caller's own originals for routing keys `active` does not set.

    Replacing the set must not erase a value the *caller* had in force before any read
    began -- only the values other reads layered on.

    Args:
        active: The record whose host keys triggered the replacement.

    Returns:
        Saved originals for every routing key absent from `active`.
    """
    return {
        key: value for key, value in _global_routing_saved.items() if key not in active
    }


def _apply_global_routing_locked() -> None:
    """Write the routing keys that are not already at their intended value.

    The caller must hold `_PATH_OPTION_LOCK`. Only differences are written: this runs on
    every read now that the window is one operation, and rewriting all six keys each
    time put six GDAL calls on a hot path for no gain.
    """
    for key, value in _desired_global_routing().items():
        if gdal.GetGlobalConfigOption(key) != value:
            gdal.SetConfigOption(key, value)


def _push_global_routing(routing: dict[str, str]) -> dict[str, str] | None:
    """Publish `routing` process-globally so a read's worker threads can read it.

    Nesting may disagree: an inner block's endpoint wins for its duration and the outer
    is replayed when it leaves. What this cannot reconcile is two *concurrent* reads of
    different custom-endpoint stores -- the process has one slot per key, so the later
    writer wins for both until it pops. The window is one operation rather than a whole
    block, which is as narrow as a getter that takes no path allows.

    Args:
        routing: Routing keys and values to publish. An empty mapping is a no-op.

    Returns:
        The record to hand `_pop_global_routing`, or None when nothing was published.
    """
    record: dict[str, str] | None = None
    if routing:
        with _PATH_OPTION_LOCK:
            if not _global_routing_stack:
                # `GetGlobalConfigOption`, not `GetConfigOption`: the latter reads this
                # thread's local layer first, so an enclosing block's deliberately
                # narrow endpoint would be saved as the "original" and then written
                # into process-global state on restore.
                _global_routing_saved.clear()
                _global_routing_saved.update(
                    {
                        key: gdal.GetGlobalConfigOption(key)
                        for key in _ENDPOINT_ROUTING_KEYS
                    }
                )
            record = dict(routing)
            _global_routing_stack.append(record)
            try:
                _apply_global_routing_locked()
            except BaseException:
                # The record is already stacked, and the caller has not received it
                # yet, so only this frame can still unwind it. Leaving it would strand
                # the endpoint process-wide and have every later pop replay it.
                #
                # The reassert can fail in turn -- the write that raised once may raise
                # again -- and letting that escape would mask the original failure and
                # skip the bookkeeping below, stranding the very key this unwind
                # exists to clear. The stack and the saved originals are restored
                # whatever the reassert does; a GDAL that will not take an option is
                # not a state this module can repair, and the first exception is the
                # one that explains why.
                _global_routing_stack.remove(record)
                try:
                    _apply_global_routing_locked()
                except Exception:
                    # `Exception`, not `BaseException`: a `KeyboardInterrupt` or
                    # `SystemExit` arriving mid-restore should still end the process,
                    # and the `finally` below runs either way, so the bookkeeping is
                    # not skipped by letting one through (python:S5754).
                    logger.exception(
                        "restoring GDAL routing options after a failed push also "
                        "failed; process-global routing may be left as the failed "
                        "push wrote it"
                    )
                finally:
                    if not _global_routing_stack:
                        _global_routing_saved.clear()
                raise
    return record


def _pop_global_routing(record: dict[str, str] | None) -> None:
    """Undo one `_push_global_routing`, leaving the remaining reads in force.

    Removed by identity, like the ambient records, so an exit on another thread unwinds
    the entry that actually published rather than whatever is on top. A record the stack
    no longer holds is tolerated: the state is reasserted from what remains either way.

    Args:
        record: The value `_push_global_routing` returned; None is a no-op.
    """
    if record is not None:
        with _PATH_OPTION_LOCK:
            for position, candidate in enumerate(_global_routing_stack):
                if candidate is record:
                    del _global_routing_stack[position]
                    break
            _apply_global_routing_locked()
            if not _global_routing_stack:
                _global_routing_saved.clear()


def _routing_thread_local(
    cfg: dict[str, str], scoped: dict[str, str], defer: bool, read_scoped: bool
) -> dict[str, str]:
    """The routing keys a custom-endpoint block must also keep thread-local, else empty.

    With a custom endpoint the routing subset (endpoint host, virtual-hosting, http/https,
    region) is published thread-local as well as bucket-scoped, because GDAL's
    region-discovery reads `CPLGetConfigOption`, not the bucket table, and would otherwise
    probe real AWS and 403 (#1338). `_routing_global` publishes the same subset
    process-globally, which is what reaches a thread that did not enter the block (#1345);
    this thread-local copy stays because it is the narrower of the two. Never a
    credential. A deferring `ambient_store_config`
    re-scope returns nothing, mirroring the push's `only_if_absent` deferral so it cannot
    outrank a deliberate block's endpoint.

    Args:
        cfg: The resolved GDAL config mapping.
        scoped: Its `_PATH_SCOPED_KEYS` subset (the bucket-scoped keys).
        defer: Whether this is a deferring ambient re-scope.
        read_scoped: Whether this block wraps one GDAL operation. Such a block
            publishes the same routing process-globally for its workers, and
            `CPLGetConfigOption` consults thread-local *first*, so a non-deferring
            read scope takes the copy as well -- otherwise an enclosing block's
            endpoint stays in force on the entering thread while the workers use the
            published one, addressing the same object to two hosts at once. A
            *deferring* re-scope still takes no copy: it fills gaps and must never
            displace an endpoint a deliberate block pinned (#1338).

    Returns:
        dict[str, str]: Routing keys to merge into the thread-local layer, or `{}`.
    """
    if defer or not _has_custom_s3_endpoint(cfg):
        return {}
    source = scoped or cfg if read_scoped else scoped
    return {key: source[key] for key in _ENDPOINT_ROUTING_KEYS if key in source}


# Store credentials supplied to `CloudConfig` without a `path=` to scope them to.
# Thread-local on purpose: the GDAL table that the VSICurl workers read is
# process-global with a single slot per key, so publishing there from a block
# that does not know its bucket cross-wires concurrent callers (#983 review C1).
# The credentials wait here instead, and an operation that *does* know its paths
# re-scopes them per bucket via `ambient_store_config`, which is the same
# narrow, already-isolated scope an explicit `path=` produces.
_AMBIENT = threading.local()

# Per-bucket records of what each live block scoped, so a dataset opened inside a
# block that named a `path=` can capture the config aimed at its own bucket and
# re-install it on later reads (#1345). Thread-local: a block's scoping is only
# relevant to opens happening on the thread that entered it.
_SCOPED = threading.local()

# What each open block of this thread put aside, oldest first. See `_close_layer`.
_LAYERS = threading.local()


@dataclass
class _Entry:
    """One active `CloudConfig.__enter__`, and everything it must undo.

    Attributes:
        saved: The thread-local values this entry put aside, from `_open_layer`.
        pushed: `(prefix, key, option)` for each path option it set, in push order.
        ambient_stack: The thread-local list its ambient record went on, or
            `None` when it made no record. Held by identity so an exit on
            another thread removes from the list the entry actually used.
        ambient_record: The record object itself, removed by identity.
        thread: Ident of the thread that entered, so an exit elsewhere knows not
            to restore a thread-local context that is not its own.
        global_routing: The routing dict this entry published process-globally, or
            `None` when it published none. Held by identity so an exit on another
            thread removes the entry's own record rather than whatever is on top.
        scoped_records: The thread-local list its per-bucket records went on, or
            `None` when it made none.
        scoped_entries: Those record objects, removed by identity.
    """

    saved: dict[str, str | None]
    pushed: list[tuple[str, str, _PathOption]]
    ambient_stack: list[dict[str, str]] | None
    ambient_record: dict[str, str] | None
    thread: int
    global_routing: dict[str, str] | None
    scoped_records: list[tuple[str, dict[str, str]]] | None
    scoped_entries: list[tuple[str, dict[str, str]]] | None


def _thread_layers() -> list[dict[str, str | None]]:
    """The values each open block of this thread put aside, oldest first."""
    layers: list[dict[str, str | None]] | None = getattr(_LAYERS, "layers", None)
    if layers is None:
        layers = []
        _LAYERS.layers = layers
    return layers


def _open_layer(options: dict[str, str]) -> dict[str, str | None]:
    """Set `options` for this thread, and return the values they replace.

    Args:
        options: The GDAL options to set.

    Returns:
        dict[str, str | None]: The replaced values, to hand to `_close_layer`.

    Raises:
        ValueError: If `options` holds `GDAL_CACHEMAX`, which GDAL has only once per process.
    """
    if "GDAL_CACHEMAX" in options:
        raise ValueError("GDAL_CACHEMAX applies to the whole process, not to one block")
    saved = {key: gdal.GetThreadLocalConfigOption(key) for key in options}
    _thread_layers().append(saved)
    for key, value in options.items():
        gdal.SetThreadLocalConfigOption(key, value)
    return saved


def _close_layer(saved: dict[str, str | None]) -> None:
    """Undo one `_open_layer`, whatever the order in which the blocks close.

    A block that closes last restores what it replaced. One that closes while a later block still
    sets the same option must leave the option alone, and hand over the value it put aside. That
    later block then restores the value from before both of them.

    Args:
        saved: What `_open_layer` returned. Closing it twice does nothing.
    """
    layers = _thread_layers()
    position = next((at for at, one in enumerate(layers) if one is saved), None)
    if position is not None:
        del layers[position]
        for key, value in saved.items():
            later = next((one for one in layers[position:] if key in one), None)
            if later is None:
                gdal.SetThreadLocalConfigOption(key, value)
            else:
                later[key] = value


def _ambient_stack() -> list[dict[str, str]]:
    """The calling thread's stack of pathless store configs, outermost first."""
    stack: list[dict[str, str]] | None = getattr(_AMBIENT, "stack", None)
    if stack is None:
        stack = []
        _AMBIENT.stack = stack
    return stack


def _ambient_options() -> dict[str, str]:
    """Every pathless store config live on this thread, merged outermost first.

    Taking only the innermost record dropped the outer blocks' keys, which then
    fell through to the process environment -- so the calling thread could sign
    with one identity and the workers with another. Merging in entry order keeps
    an inner block's override of a key while retaining the keys it says nothing
    about.

    Credentials do not layer that way. A block supplying any key of a credential
    family replaces that family outright, so two nested blocks naming different
    stores -- both using the `AWS_*` namespace -- cannot produce one read holding
    an inner key and an outer secret. Keys outside a family (an endpoint, a
    region) still layer, so narrowing one of those inherits the identity above.

    Returns:
        dict[str, str]: The merged options, empty when no pathless credentialed
        block is open on this thread.

    Examples:
        - An inner block overrides one key and inherits the rest:
            ```python
            >>> from pyramids.base.remote import CloudConfig, _ambient_options
            >>> with CloudConfig(extra={"AWS_S3_ENDPOINT": "outer", "AWS_REGION": "eu"}):
            ...     with CloudConfig(extra={"AWS_S3_ENDPOINT": "inner"}):
            ...         sorted(_ambient_options().items())
            [('AWS_REGION', 'eu'), ('AWS_S3_ENDPOINT', 'inner')]

            ```
        - Outside any pathless block it is empty:
            ```python
            >>> from pyramids.base.remote import _ambient_options
            >>> _ambient_options()
            {}

            ```
    """
    merged: dict[str, str] = {}
    with _PATH_OPTION_LOCK:
        snapshot = list(_ambient_stack())
    for record in snapshot:
        # A block that supplies any key of a credential family replaces that
        # family outright. Plain `update` merged them, so an inner block naming
        # a different store inherited the outer block's secret and the dataset
        # sent one store's credentials to the other's endpoint. Keys outside a
        # family (an endpoint, a region) still layer.
        for family in _CREDENTIAL_FAMILIES:
            if any(key in family for key in record):
                for key in [key for key in merged if key in family]:
                    del merged[key]
        merged.update(record)
    return merged


def _drop_ambient(
    stack: list[dict[str, str]] | None, record: dict[str, str] | None
) -> None:
    """Remove one ambient record from the list it was appended to, by identity.

    Popping the *current* thread's stack was wrong twice over: an exit on another
    thread raised `IndexError` (swallowed by a GC finalizer) and left the
    entering thread's record live forever, so a later read on that pooled thread
    re-scoped a dead block's credentials.

    Args:
        stack: The list the record was appended to, or `None` if there was none.
        record: The record object to remove, matched by identity.

    Returns:
        None: `stack` is mutated in place. A record that is already gone is not
        an error — a finalizer can run after an explicit close.
    """
    if stack is None or record is None:
        return
    # Under the shared lock: the list is thread-local in where it is *stored*,
    # not in who mutates it -- a foreign-thread exit deletes from it while the
    # owning thread may be iterating the same list in `_ambient_options`. A list
    # does not raise on concurrent mutation, so the failure would be a silently
    # skipped record rather than an error.
    with _PATH_OPTION_LOCK:
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] is record:
                del stack[index]
                break


def ambient_store_config(
    path: str | Sequence[str] | None,
) -> AbstractContextManager[Any]:
    """Re-scope a pathless `CloudConfig` onto the paths an operation is about to read.

    A caller who writes `with CloudConfig(extra=env): merge_rasters(srcs, dst)`
    has supplied credentials but not told `CloudConfig` which bucket they are
    for, so they cannot be given to GDAL's VSICurl worker threads safely. The
    operation knows: it holds the source paths. Wrapping its body in this
    re-enters those credentials bound to those paths, which scopes them per
    bucket -- worker-visible, and isolated from any other bucket a concurrent
    read may be using. Every pathless block live on this thread contributes,
    innermost winning per key.

    The re-scope defers: a key this bucket already carries from an explicit
    `path=` block is left alone, so a broad pathless config can never outrank a
    narrower deliberate one.

    Args:
        path: The `/vsi*` path or URL the operation will read, or a sequence of
            them. `None` or paths naming no object-store bucket yield a no-op.

    Returns:
        Any: A `CloudConfig` bound to `path` when the calling thread is inside a
        pathless credentialed block, otherwise a `contextlib.nullcontext`.

    Examples:
        - Outside any `CloudConfig`, it is a no-op:
            ```python
            >>> from contextlib import nullcontext
            >>> from pyramids.base.remote import ambient_store_config
            >>> isinstance(ambient_store_config("/vsis3/bucket/a.tif"), nullcontext)
            True

            ```
        - Inside a pathless block, it yields a config carrying those credentials:
            ```python
            >>> from pyramids.base.remote import CloudConfig, ambient_store_config
            >>> with CloudConfig(extra={"AWS_S3_ENDPOINT": "eodata.example"}):
            ...     rescoped = ambient_store_config("/vsis3/eodata/a.tif")
            ...     rescoped.as_gdal_config()
            {'AWS_S3_ENDPOINT': 'eodata.example'}

            ```

    Note:
        The credentials are scoped onto **every** bucket in `path`. A caller who
        supplied one credential set for an operation spanning two buckets is
        taken at their word — there is no second set to choose between — so a
        mosaic across two stores applies the same credentials to both.

        Where an operation also installs its own config (a signer, say), the two
        merge per key: the operation's values win for the keys it sets, and the
        ambient ones fill in the rest. That is what lets a bearer token
        supplement an endpoint supplied further out.

    Note:
        Two mechanisms share this work, and neither is total.

        This one covers operations that read *inside* the call: `merge_rasters`,
        `stack_bands` and `read_windows`. It scopes onto every bucket in `path`,
        and where the operation installs its own config (a signer) the two merge
        per key, that config winning for the keys it sets.

        A read whose bytes arrive later is covered by the second: `RasterBase`
        and `DatasetCollection` capture the ambient config when opened from an
        object store, and re-install it per read. That reaches the methods
        carrying `@under_gdal_env` — `read_array`, `read_part`, `preview`,
        `point`, `read_tile`, `to_file`, `info`, `is_cog`, `validate_cog` — and
        the reopen paths (thread-safe handles, lazy chunks, unpickle). Operations
        that fan out their own GETs without that decorator, such as `crop`,
        `align`, `to_crs` and the `gdal.Warp`-backed ones, are **not** covered by
        this re-scope. Give those an explicit `path=`: a bucket scope is read by
        the worker threads too, so it covers their credentials.

        What a bucket scope cannot cover is bucket region-discovery, which asks
        through the pathless `CPLGetConfigOption` and so cannot match a path. That
        is why a read of a custom-endpoint store publishes the routing subset
        process-globally for the duration of the read (#1345).

        Only the credential/endpoint subset (:data:`_PATH_SCOPED_KEYS`) travels.
        Provider-bootstrap keys (`AWS_PROFILE`, `AWS_CONFIG_FILE`,
        `GOOGLE_APPLICATION_CREDENTIALS`) and the `GDAL_HTTP_*` tuning do not —
        measured: a block of `{AWS_PROFILE, AWS_ACCESS_KEY_ID,
        GDAL_HTTP_TIMEOUT}` captures `['AWS_ACCESS_KEY_ID']` alone.

    Warning:
        A captured config has no expiry. A dataset opened under a short-lived
        token keeps re-installing that token on every read long after the block
        that supplied it closed, which is not what a context manager suggests.
        Reopen the dataset when the credentials rotate.

    See Also:
        CloudConfig: Records the config when entered without a usable `path=`.
    """
    options = _ambient_options()
    if not options and path is not None:
        # A caller who named a `path=` records nothing ambiently, so there is no
        # ambient config to re-scope -- but the operation still fans its reads across
        # GDAL's own threads, and they still need the endpoint. Fall back to what a
        # live block scoped onto these very buckets. Verified against CDSE: without
        # this, `with CloudConfig(extra=env, path=obj): merge_rasters([obj], dst)`
        # still had a worker switch to `s3.us-east-2.amazonaws.com` and 403 (#1345).
        for candidate in (path,) if isinstance(path, str) else path:
            options = {**bucket_scoped_options(candidate), **options}
    if not options or path is None:
        return nullcontext()
    rescoped = _read_scope(CloudConfig(extra=options, path=path))
    rescoped._defer = True
    # No bucket in `path` means nothing can be scoped, and entering anyway would
    # record a second, duplicate ambient entry for the same credentials.
    return rescoped if rescoped._bucket_prefixes() else nullcontext()


# The archive VSI prefixes a chained path stacks in front of the real store
# (`/vsizip//vsis3/bucket/a.zip/x.tif`), stripped before the bucket is read.
_ARCHIVE_CHAIN_PREFIXES: tuple[str, ...] = (_VSIZIP, _VSITAR, _VSIGZIP)


def bucket_scoped_options(path: str) -> dict[str, str]:
    """The store options a live block on this thread scoped to `path`'s own bucket.

    A dataset opened inside `with CloudConfig(extra=env, path=obj):` captures nothing
    through `_ambient_options`, which is empty whenever the caller named a path -- a
    recorded config would otherwise be picked up by any unrelated dataset opened during
    that block. Without something to capture, a read after the block closes leaves the
    workers blind and #1345 persists for that form.

    The values are read from this module's own per-prefix record, not from
    `gdal.GetPathSpecificOption`: that getter falls through to `CPLGetConfigOption` for
    any key the prefix does not set, so it cannot tell a bucket that was deliberately
    configured from one whose keys merely exist in the process environment. Reading it
    would have captured a developer's exported credentials into every remote dataset.

    Args:
        path: The dataset's source path, in any spelling `_bucket_prefix` accepts.

    Returns:
        The options live blocks scoped to that bucket, merged outermost first, or `{}`
        when the path names no object store or no block scoped it.
    """
    merged: dict[str, str] = {}
    prefix = _bucket_prefix(path)
    if prefix is not None:
        for scoped_prefix, options in _scoped_records():
            if scoped_prefix == prefix:
                merged.update(options)
    return merged


def _scoped_records() -> list[tuple[str, dict[str, str]]]:
    """This thread's live `(bucket prefix, options)` records, outermost first."""
    records: list[tuple[str, dict[str, str]]] | None = getattr(_SCOPED, "records", None)
    if records is None:
        records = []
        _SCOPED.records = records
    return records


def _drop_scoped_records(
    records: list[tuple[str, dict[str, str]]] | None,
    entries: list[tuple[str, dict[str, str]]] | None,
) -> None:
    """Remove `entries` from `records` by identity.

    Identity rather than position, like `_drop_ambient`: an exit may run on another
    thread or out of order, and removing whatever sits on top would strip a live
    block's record instead of this one's.

    Args:
        records: The list the entries were appended to, or None when none were.
        entries: The record objects to remove, or None.
    """
    if records is not None and entries is not None:
        for entry in entries:
            for position, candidate in enumerate(records):
                if candidate is entry:
                    del records[position]
                    break


def _bucket_prefix(path: str) -> str | None:
    """The `/vsi<store>/<bucket>/` a path's credentials scope to, or ``None``.

    GDAL path-specific options are keyed by a raw string prefix, matched
    longest-first. The key therefore ends in a **trailing slash**: without it
    `/vsis3/eodata` would also match sibling buckets whose name merely starts the
    same (`/vsis3/eodata2/...`, `/vsis3/eodata-public/...`), leaking one bucket's
    endpoint and secret key to another. A real object read always carries a
    `/<key>` suffix, so `/vsis3/eodata/` still matches `/vsis3/eodata/S2/x.jp2`.

    An archive chain (`/vsizip//vsis3/bucket/...`) is seen past to the underlying
    store, and the ``_streaming`` twin of each store keys on its own prefix. Only
    the object-store handlers have a bucket to key on; anything else (a local
    file, a plain ``/vsicurl/`` URL) returns ``None`` and its config stays
    thread-local.

    Args:
        path: A user path or URL. Converted to VSI form first, so ``s3://b/k``
            and ``/vsis3/b/k`` both key on ``/vsis3/b/``.

    Returns:
        str | None: ``/vsis3/<bucket>/`` (or the gs/az/adls/oss/swift/streaming
        equivalent), or ``None`` when the path names no object-store bucket.
    """
    try:
        # Inside the guard with `_to_vsi`: the container unwrap is a regex match,
        # which raises on a non-string just as `_to_vsi` does, and this runs on
        # every dataset construction -- it has to answer, not propagate.
        inner = _strip_container_prefix(path)
        vsi = _to_vsi(inner)
    except (ValueError, TypeError):
        return None
    return _object_store_key(_strip_archive_chain(vsi))


# A container driver prefix is two characters or more -- `NETCDF`, `ZARR`,
# `HDF5` -- which also keeps a single-letter Windows drive (`D:"..."`) from
# being read as one. The path is quoted in the form GDAL usually emits and bare
# in the form it also accepts; the bare branch stops at the next colon, so a
# URL-bearing subdataset keeps its quotes to be parsed correctly.
# `(?!//)` keeps a URL scheme from being read as a container driver: without it
# `s3://bucket/a.tif` matched with `bare` = `//bucket/a.tif`, the scheme eaten, so
# `_to_vsi` could not recognise it and the path yielded no bucket at all -- every
# mechanism keyed on the bucket (credential scoping, the thread-local routing copy,
# and the process-global one) silently did nothing for `CloudConfig(path="s3://...")`
# even though the read itself reaches GDAL as `/vsis3/...`.
_CONTAINER_SOURCE = re.compile(
    r'^[A-Za-z]\w+:(?!//)'
    r'(?:"(?P<quoted>[^"]+)"|(?P<bare>(?:[A-Za-z]\w+://)?[^:"]+))'
)


def _strip_container_prefix(path: str) -> str:
    """Unwrap a container driver's connection string to the file it addresses.

    GDAL addresses one array inside a container as
    ``NETCDF:"/vsis3/bucket/x.nc":tas`` — and `ZARR:`, `HDF5:` and friends use the
    same shape. The store is in the quoted part, so reading the outer string
    directly finds no bucket and a remote NetCDFBase or Zarr looks local, which is
    how #983 survived for those formats after it was fixed for plain rasters.

    Args:
        path: A user path, VSI path, or container connection string.

    Returns:
        str: The quoted inner path when `path` is a container connection string,
        otherwise `path` unchanged.

    Examples:
        - A NetCDF subdataset resolves to the file it lives in, quoted or not:
            ```python
            >>> from pyramids.base.remote import _strip_container_prefix
            >>> _strip_container_prefix('NETCDF:"/vsis3/eodata/x.nc":tas')
            '/vsis3/eodata/x.nc'
            >>> _strip_container_prefix("NETCDF:/vsis3/eodata/x.nc:tas")
            '/vsis3/eodata/x.nc'

            ```
        - A Windows drive letter is not a driver prefix:
            ```python
            >>> from pyramids.base.remote import _strip_container_prefix
            >>> _strip_container_prefix('D:"foo/bar.tif"')
            'D:"foo/bar.tif"'

            ```
        - Anything else is returned untouched:
            ```python
            >>> _strip_container_prefix("/vsis3/eodata/x.tif")
            '/vsis3/eodata/x.tif'

            ```
    """
    match = _CONTAINER_SOURCE.match(path)
    return (match.group("quoted") or match.group("bare")) if match else path


def _strip_archive_chain(vsi: str) -> str:
    """Remove any stacked archive VSI prefixes, so the underlying store shows.

    Args:
        vsi: A VSI path, possibly chained (`/vsizip//vsis3/...`).

    Returns:
        str: The path with every leading archive prefix removed.
    """
    while vsi.startswith(_ARCHIVE_CHAIN_PREFIXES):
        for archive in _ARCHIVE_CHAIN_PREFIXES:
            if vsi.startswith(archive):
                vsi = vsi[len(archive) :]
                break
    return vsi


def _object_store_key(vsi: str) -> str | None:
    """The `/vsi<store>/<bucket>/` key for an object-store path, or ``None``.

    Args:
        vsi: A VSI path with any archive chain already stripped.

    Returns:
        str | None: The bucket key (trailing slash), or ``None`` when the path
        names no object store.
    """
    for store in _OBJECT_STORE_VSI_PREFIXES:
        for handler in (store, f"{store[:-1]}_streaming/"):
            if vsi.startswith(handler):
                bucket = vsi[len(handler) :].split("/", 1)[0]
                return f"{handler}{bucket}/" if bucket else None
    return None


# GDAL path-specific options are process-global shared state, so restoring them
# needs bookkeeping the plain `gdal.config_options` save/restore does not give:
# `GetPathSpecificOption` merges with the global config, so it cannot report what
# a block set. This registry stacks the values pyramids itself sets per
# (prefix, key), so a nested same-bucket block restores the outer block's value
# instead of unsetting it. Same-bucket writes from *different threads* with
# *different* credentials still race — inherent to GDAL's global model, and the
# reason a store should be opened with one credential set at a time.
_PATH_OPTION_LOCK = threading.Lock()


@dataclass(eq=False)
class _PathOption:
    """One value that a block set for a `(prefix, key)`.

    Two blocks may set equal values, so a block finds its own by identity.

    Attributes:
        value: The option's value.
    """

    value: str


_PATH_OPTION_STACK: dict[tuple[str, str], list[_PathOption]] = {}


# The credential families a path scope must treat atomically. Deferring key by
# key let a broad pathless block fill the gaps an explicit block left: its
# `AWS_NO_SIGN_REQUEST` turned an authenticated read anonymous, and its session
# token was signed alongside another identity's access key. A SigV4 request is
# built from the whole set, so the set is what defers.
#
# Only the keys that *define an identity* belong here. `AWS_REQUEST_PAYER` and
# `GS_USER_PROJECT` say who is billed, not who is reading: including them meant
# an explicit `CloudConfig(aws_request_payer=True, path=...)` claimed the family
# and hid the ambient block's credentials entirely, so the read went out
# unsigned. They defer key by key like any other option.
_CREDENTIAL_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_NO_SIGN_REQUEST",
        }
    ),
    frozenset(
        {
            "GS_ACCESS_KEY_ID",
            "GS_SECRET_ACCESS_KEY",
            "GS_OAUTH2_REFRESH_TOKEN",
            "GS_NO_SIGN_REQUEST",
        }
    ),
    frozenset(
        {
            "AZURE_STORAGE_ACCOUNT",
            "AZURE_STORAGE_ACCESS_KEY",
            "AZURE_STORAGE_SAS_TOKEN",
            "AZURE_STORAGE_CONNECTION_STRING",
            "AZURE_NO_SIGN_REQUEST",
        }
    ),
    frozenset({"OSS_ACCESS_KEY_ID", "OSS_SECRET_ACCESS_KEY"}),
    frozenset(
        {
            "SWIFT_STORAGE_URL",
            "SWIFT_AUTH_TOKEN",
            "SWIFT_AUTH_V1_URL",
            "SWIFT_USER",
            "SWIFT_KEY",
        }
    ),
)


def _family_of(key: str) -> frozenset[str] | None:
    """The credential family `key` belongs to, or `None` when it stands alone.

    A deferring push consults this so it can skip a whole family at once. Half
    an identity is worse than none: an ambient `AWS_NO_SIGN_REQUEST` filling the
    gap an explicit block left turned an authenticated read anonymous, and an
    ambient session token was signed alongside another identity's access key.

    Args:
        key: A GDAL config option name.

    Returns:
        frozenset[str] | None: Every key of the family `key` belongs to, or
        `None` for an option that is not part of one (a transport knob, a
        region, an endpoint).

    Examples:
        - A secret and the anonymous flag share the AWS family:
            ```python
            >>> from pyramids.base.remote import _family_of
            >>> "AWS_NO_SIGN_REQUEST" in _family_of("AWS_SECRET_ACCESS_KEY")
            True

            ```
        - An endpoint stands alone, so it is deferred key by key:
            ```python
            >>> from pyramids.base.remote import _family_of
            >>> _family_of("AWS_S3_ENDPOINT") is None
            True
            >>> _family_of("GDAL_HTTP_TIMEOUT") is None
            True

            ```
    """
    found: frozenset[str] | None = None
    for family in _CREDENTIAL_FAMILIES:
        if key in family:
            found = family
            break
    return found


def _push_path_option(
    prefix: str,
    options: Mapping[str, str],
    recorded: list[tuple[str, str, _PathOption]],
    *,
    only_if_absent: bool = False,
) -> None:
    """Set path-specific options under `prefix`, recording each for restore.

    `recorded` is appended to inside the lock, together with the GDAL write it
    corresponds to, so the two cannot diverge. Writing first and bookkeeping
    afterwards left a window where an async exception (`KeyboardInterrupt`, a
    killed thread) stranded a live value in the process-global table that nothing
    would ever pop. The window is narrowed, not eliminated: an exception can
    still land between two keys of the same mapping, leaving the earlier ones
    recorded — which the caller's rollback then unwinds correctly.

    Args:
        prefix: The path prefix to key the options on, ending in a slash.
        options: The option names and values to set under `prefix`.
        recorded: Collects `(prefix, key, option)` for every option actually pushed,
            in push order, for the caller to unwind in reverse. A key skipped under
            `only_if_absent` is not recorded, so unwinding never pops a value
            this call did not set. Mutated in place; the function returns
            nothing.
        only_if_absent: Leave a key alone when this prefix already carries a
            pyramids-pushed value for it. Used by the ambient re-scope so a broad
            pathless config cannot override a narrower explicit `path=` block.
    """
    with _PATH_OPTION_LOCK:
        if only_if_absent:
            # Which families this prefix already carries. A family that is
            # present at all is skipped entirely, so a deferring push can never
            # contribute half an identity.
            claimed = {
                family
                for (claimed_prefix, claimed_key) in _PATH_OPTION_STACK
                if claimed_prefix == prefix
                for family in (_family_of(claimed_key),)
                if family is not None
            }
        for key, value in options.items():
            stack = _PATH_OPTION_STACK.get((prefix, key))
            if only_if_absent and stack:
                # This exact key is already set and must not be overridden --
                # but it still has to be *pushed*, carrying the value already in
                # force. Skipping it unbalanced the stack: a second reader of the
                # same bucket recorded nothing, so the first one's exit popped
                # the option out from under it mid-read. Checked before the
                # family rule, which is about the *other* keys of an identity.
                value = stack[-1].value
            elif only_if_absent and _family_of(key) in claimed:
                # A different key of this credential family is already set for
                # this prefix by a deliberate block. Contributing to someone
                # else's identity is worse than contributing nothing, so this key
                # is not set -- and not recorded, since nothing was pushed.
                continue
            if stack is None:
                stack = _PATH_OPTION_STACK.setdefault((prefix, key), [])
            already_current = bool(stack) and stack[-1].value == value
            option = _PathOption(value)
            stack.append(option)
            recorded.append((prefix, key, option))
            if not already_current:
                gdal.SetPathSpecificOption(prefix, key, value)


def _pop_path_option(prefix: str, key: str, option: _PathOption) -> None:
    """Take back one value of :func:`_push_path_option`, whatever was pushed after it.

    Popping the end of the stack took the value of a newer block when an outer one closed first, and
    put the closed block's credentials back in force.

    Args:
        prefix: The path prefix the option was set on.
        key: The option's name.
        option: What `_push_path_option` recorded. One that is gone already is ignored.
    """
    with _PATH_OPTION_LOCK:
        stack = _PATH_OPTION_STACK.get((prefix, key), [])
        position = next((at for at, one in enumerate(stack) if one is option), None)
        if position is not None:
            was_in_force = position == len(stack) - 1
            del stack[position]
            if not stack:
                gdal.SetPathSpecificOption(prefix, key, None)
                del _PATH_OPTION_STACK[(prefix, key)]
            elif was_in_force:
                gdal.SetPathSpecificOption(prefix, key, stack[-1].value)


@dataclass
class CloudConfig:
    """Context manager setting GDAL config options for cloud I/O.

    Honors environment variables by default — construct with no args
    and GDAL reads `AWS_*`, `GS_*`, `AZURE_*` from the process
    environment. Provide explicit credentials to override for a single
    block of operations.

    Field → GDAL option map:

    ================================ ==================================
    Field GDAL config option
    ================================ ==================================
    `aws_access_key_id`              `AWS_ACCESS_KEY_ID`
    `aws_secret_access_key`          `AWS_SECRET_ACCESS_KEY`
    `aws_session_token`              `AWS_SESSION_TOKEN`
    `aws_region`                     `AWS_REGION` + `AWS_DEFAULT_REGION`
    `aws_no_sign_request=True`       `AWS_NO_SIGN_REQUEST=YES`
    `aws_request_payer=True`         `AWS_REQUEST_PAYER=requester`
    `aws_virtual_hosting=False`      `AWS_VIRTUAL_HOSTING=FALSE` (True -> `TRUE`)
    `gs_oauth2_refresh_token`        `GS_OAUTH2_REFRESH_TOKEN`
    `gs_access_key_id`               `GS_ACCESS_KEY_ID`
    `gs_secret_access_key`           `GS_SECRET_ACCESS_KEY`
    `azure_storage_account`          `AZURE_STORAGE_ACCOUNT`
    `azure_storage_access_key`       `AZURE_STORAGE_ACCESS_KEY`
    `azure_storage_sas_token`         `AZURE_STORAGE_SAS_TOKEN`
    `azure_no_sign_request=True`      `AZURE_NO_SIGN_REQUEST=YES`
    `http_max_retry`                 `GDAL_HTTP_MAX_RETRY`
    `http_retry_delay`               `GDAL_HTTP_RETRY_DELAY` (seconds)
    `http_timeout`                   `GDAL_HTTP_TIMEOUT` (seconds)
    `vsi_cache=True`                 `VSI_CACHE=TRUE` (False -> `FALSE`)
    `curl_cache_size`                `CPL_VSIL_CURL_CACHE_SIZE` (bytes)
    `vsicurl_tuning=True`            fast-read preset (see below)
    `extra={"KEY": "VALUE",...}`      verbatim passthrough
    ================================ ==================================

    The HTTP knobs apply to GDAL's `/vsicurl/` family (so `s3://`,
    `gs://`, `az://`, `abfs://`, `abfss://`, `http(s)://` all benefit). `vsi_cache`
    toggles GDAL's in-memory range cache for `/vsicurl/`-style readers
    — useful when re-reading the same remote chunks (e.g. iterating over
    blocks of a single COG). Set `vsi_cache=None` (default) to leave
    whatever the process-wide setting is in place. `curl_cache_size`
    sizes that per-handle range cache in bytes; pair it with `vsi_cache=True`
    to widen the window GDAL keeps before re-fetching.

    `vsicurl_tuning=True` enables a standard fast-cloud-read preset that
    avoids the most common `/vsicurl/` slow paths — it skips the directory
    listing GDAL otherwise issues on every open
    (`GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR`) and turns on HTTP/2
    multiplexing and batched/merged byte-range requests
    (`GDAL_HTTP_MULTIPLEX`, `GDAL_HTTP_VERSION=2`, `GDAL_HTTP_MULTIRANGE`,
    `GDAL_HTTP_MERGE_CONSECUTIVE_RANGES`). Any of these can be overridden via
    `extra` (which always wins), and the preset never clobbers an explicit
    scalar field. Leave it `False` (default) for directory-style stores
    (e.g. opening a multi-file Zarr group) where the readdir skip would hide
    sibling chunks.

    `aws_virtual_hosting=False` requests path-style S3 addressing (the bucket in
    the request path rather than the host); the anonymous-S3 reader uses it to
    dodge an unfollowed `301 PermanentRedirect` GDAL hits on the data-chunk GET
    for some buckets (e.g. us-east-1 NWM — #560). `None` (default) leaves GDAL's
    default virtual-hosted addressing.

    Examples:
        - Override the AWS region for a single operation:
            ```python
            >>> from pyramids.base.remote import CloudConfig  # doctest: +SKIP
            >>> with CloudConfig(aws_region="us-east-1"):  # doctest: +SKIP
            ...     ds = Dataset.read_file("s3://bucket/scene.tif")

            ```
        - Anonymous access to a public bucket:
            ```python
            >>> with CloudConfig(aws_no_sign_request=True):  # doctest: +SKIP
            ...     ds = Dataset.read_file("s3://public/x.tif")

            ```
        - Inspect the config dict without entering the block:
            ```python
            >>> CloudConfig(aws_region="eu-west-1").as_gdal_config()
            {'AWS_REGION': 'eu-west-1', 'AWS_DEFAULT_REGION': 'eu-west-1'}

            ```
        - Inspect the HTTP retry / timeout knobs without entering the block —
          useful for flaky cloud sources (e.g. large COG reads over /vsicurl/):
            ```python
            >>> cfg = CloudConfig(
            ...     http_max_retry=5,
            ...     http_retry_delay=2.0,
            ...     http_timeout=60,
            ...     vsi_cache=True,
            ... ).as_gdal_config()
            >>> sorted(cfg.items())
            [('GDAL_HTTP_MAX_RETRY', '5'), ('GDAL_HTTP_RETRY_DELAY', '2.0'), ('GDAL_HTTP_TIMEOUT', '60'), ('VSI_CACHE', 'TRUE')]

            ```

    Note:
        Pass `path=` (the source `/vsi*` path or URL, or a list of them) so a
        store's credentials and endpoint reach GDAL's VSICurl worker threads. A
        large read farms its byte-range GETs onto workers that do not inherit
        thread-local config, so without `path=` a custom `AWS_S3_ENDPOINT` set
        here would be invisible to them and a non-AWS store would fall back to
        real AWS and 403 (#983). With `path=`, the credential/endpoint subset
        (:data:`_PATH_SCOPED_KEYS`) is applied per bucket via
        `gdal.SetPathSpecificOption`, which is worker-visible; the HTTP transport
        knobs stay thread-local.

        Without `path=`, that subset stays thread-local and is additionally
        recorded for the calling thread, so an operation that *does* know its
        paths can re-scope it per bucket — see :func:`ambient_store_config`,
        which `merge_rasters` applies to its sources. The credentials are never
        published handler-wide: that table is process-global with one slot per
        key, so two concurrent callers would cross-wire.

        Path-specific options are process-global shared state. Concurrent reads
        of *different* buckets keep their credentials isolated by their distinct
        bucket keys -- though not the routing subset, which a custom-endpoint read
        publishes process-globally while it runs (#1345); a
        nested same-bucket block restores the outer block's value on exit. Two
        threads reading the *same* bucket with *different* credentials at the
        same time is not supported — GDAL has one global slot per (bucket, key),
        so open a store with one credential set at a time.

        Reading a bucket-scoped key back with `gdal.GetConfigOption` does not
        return what GDAL will use: the bucket branch moves those keys out of
        thread-local storage. Which value the readback reports depends on the
        nesting order, and it is never authoritative — the path-specific value
        is what GDAL honours.

        A path-specific option beats thread-local config unconditionally, so a
        **pathless block nested inside a bucket-scoped one cannot override it**
        for that bucket, on the calling thread or in the workers. Give the inner
        block the same `path=` when it is meant to take effect.

        Blocks of one thread may close in any order, as when a finalizer closes one
        late. The newest block that is still open stays in force, and the last one to
        close leaves the options as they were before the first.

    See Also:
        - :meth:`as_gdal_config`: the mapping whose options this context
          manager sets.
        - GDAL's :file:`gdal.org/user/configoptions.html` and the
          :file:`gdal.org/user/virtual_file_systems.html#vsicurl-http-https-ftp-files-random-access`
          pages for the full list of HTTP / VSI knobs that `extra=` can
          forward (`GDAL_HTTP_USERAGENT`, `GDAL_HTTP_PROXY`,
          `CPL_VSIL_CURL_USE_HEAD`, `CPL_VSIL_CURL_CACHE_SIZE`, …).
    """

    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    aws_region: str | None = None
    aws_no_sign_request: bool = False
    aws_request_payer: bool = False
    aws_virtual_hosting: bool | None = None
    gs_oauth2_refresh_token: str | None = None
    gs_access_key_id: str | None = None
    gs_secret_access_key: str | None = None
    azure_storage_account: str | None = None
    azure_storage_access_key: str | None = None
    azure_storage_sas_token: str | None = None
    azure_no_sign_request: bool = False
    http_max_retry: int | None = None
    http_retry_delay: float | None = None
    http_timeout: int | None = None
    vsi_cache: bool | None = None
    curl_cache_size: int | None = None
    vsicurl_tuning: bool = False
    extra: Mapping[str, str] = field(default_factory=dict)
    path: str | Sequence[str] | None = None
    # Set by `ambient_store_config`: this config re-scopes credentials a broader
    # pathless block supplied, so it must not override a key the bucket already
    # carries from an explicit `path=` block.
    _defer: bool = field(default=False, init=False, repr=False, compare=False)
    # Whether this block wraps one GDAL operation rather than a span of user code.
    # Only these publish the routing subset process-globally (#1345): the window
    # is the operation, not the caller's block, because a global endpoint held any
    # longer re-addresses every other store in the process. Set by the internal
    # helpers that wrap an operation, never by a caller's own `CloudConfig(...)`.
    _read_scoped: bool = field(default=False, init=False, repr=False, compare=False)
    # One record per *active* entry, not per instance: the same CloudConfig may be
    # re-entered while already open (an engine method wrapping another on the same
    # dataset), and may be entered on several threads at once. `__exit__` takes the
    # innermost entry belonging to the calling thread; the ambient record is removed
    # by identity from the list it was appended to, so a foreign-thread exit -- a
    # generator finalized by GC -- cleans up without touching a stranger's entry.
    _entries: list[_Entry] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Reject the mutually-exclusive anonymous + Requester-Pays combination.

        Raises:
            ValueError: When both `aws_no_sign_request` and
                `aws_request_payer` are set — AWS rejects anonymous requests
                to Requester-Pays buckets, so the pair can never succeed.
        """
        if self.aws_no_sign_request and self.aws_request_payer:
            raise ValueError(
                "aws_no_sign_request and aws_request_payer are mutually "
                "exclusive: AWS rejects anonymous access to Requester-Pays "
                "buckets."
            )

    def as_gdal_config(self) -> dict[str, str]:
        """Map dataclass fields to GDAL config option keys.

        Returns:
            Dict suitable for :func:`gdal.config_options`. None-valued
            fields are dropped; `aws_no_sign_request=True` becomes
            `AWS_NO_SIGN_REQUEST=YES`; `extra` entries are merged
            in verbatim and override explicit fields on conflict.

        Examples:
            - A single AWS field produces a one-entry config:
                ```python
                >>> CloudConfig(aws_region="us-east-1").as_gdal_config()
                {'AWS_REGION': 'us-east-1', 'AWS_DEFAULT_REGION': 'us-east-1'}

                ```
            - Anonymous access maps to AWS_NO_SIGN_REQUEST=YES:
                ```python
                >>> CloudConfig(aws_no_sign_request=True).as_gdal_config()
                {'AWS_NO_SIGN_REQUEST': 'YES'}

                ```
            - None-valued fields are dropped; extras pass through:
                ```python
                >>> cfg = CloudConfig(
                ...     aws_region="eu-west-1",
                ...     extra={"CPL_CURL_VERBOSE": "YES"},
                ... ).as_gdal_config()
                >>> sorted(cfg.items())
                [('AWS_DEFAULT_REGION', 'eu-west-1'), ('AWS_REGION', 'eu-west-1'), ('CPL_CURL_VERBOSE', 'YES')]

                ```
            - HTTP retry/timeout knobs apply to every `/vsicurl/`-backed reader:
                ```python
                >>> cfg = CloudConfig(
                ...     http_max_retry=5,
                ...     http_retry_delay=2.0,
                ...     http_timeout=60,
                ... ).as_gdal_config()
                >>> sorted(cfg.items())
                [('GDAL_HTTP_MAX_RETRY', '5'), ('GDAL_HTTP_RETRY_DELAY', '2.0'), ('GDAL_HTTP_TIMEOUT', '60')]

                ```
            - ``vsi_cache=True`` / ``False`` maps to ``VSI_CACHE=TRUE`` / ``FALSE``:
                ```python
                >>> CloudConfig(vsi_cache=True).as_gdal_config()
                {'VSI_CACHE': 'TRUE'}
                >>> CloudConfig(vsi_cache=False).as_gdal_config()
                {'VSI_CACHE': 'FALSE'}

                ```
            - ``aws_virtual_hosting=False`` requests path-style S3 addressing (#560):
                ```python
                >>> CloudConfig(aws_virtual_hosting=False).as_gdal_config()
                {'AWS_VIRTUAL_HOSTING': 'FALSE'}

                ```
            - ``vsicurl_tuning=True`` adds the fast single-file cloud-read preset:
                ```python
                >>> cfg = CloudConfig(vsicurl_tuning=True).as_gdal_config()
                >>> sorted(cfg.items())  # doctest: +NORMALIZE_WHITESPACE
                [('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR'),
                 ('GDAL_HTTP_MAX_RETRY', '5'),
                 ('GDAL_HTTP_MERGE_CONSECUTIVE_RANGES', 'YES'),
                 ('GDAL_HTTP_MULTIPLEX', 'YES'),
                 ('GDAL_HTTP_MULTIRANGE', 'YES'),
                 ('GDAL_HTTP_RETRY_DELAY', '0.5'),
                 ('GDAL_HTTP_VERSION', '2'),
                 ('VSI_CACHE', 'TRUE')]

                ```
            - ``extra`` still overrides a preset knob, and ``curl_cache_size`` sizes
                the range cache:
                ```python
                >>> cfg = CloudConfig(
                ...     vsicurl_tuning=True,
                ...     curl_cache_size=200_000_000,
                ...     extra={"GDAL_HTTP_VERSION": "1.1"},
                ... ).as_gdal_config()
                >>> cfg["GDAL_HTTP_VERSION"]
                '1.1'
                >>> cfg["CPL_VSIL_CURL_CACHE_SIZE"]
                '200000000'

                ```
            - ``extra`` overrides any explicit field on key conflict (the
                escape hatch wins):
                ```python
                >>> CloudConfig(
                ...     http_max_retry=3,
                ...     extra={"GDAL_HTTP_MAX_RETRY": "9"},
                ... ).as_gdal_config()
                {'GDAL_HTTP_MAX_RETRY': '9'}

                ```
        """
        mapping: dict[str, Any] = {
            "AWS_ACCESS_KEY_ID": self.aws_access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.aws_secret_access_key,
            "AWS_SESSION_TOKEN": self.aws_session_token,
            "AWS_REGION": self.aws_region,
            # GDAL's /vsis3 resolves the bucket region from AWS_REGION *or*
            # AWS_DEFAULT_REGION; if only one is set the other can leak from the
            # process environment and send the request to the wrong endpoint
            # (a 301 PermanentRedirect). Drive both from the single field so an
            # explicit region always wins over an inherited env default.
            "AWS_DEFAULT_REGION": self.aws_region,
            "GS_OAUTH2_REFRESH_TOKEN": self.gs_oauth2_refresh_token,
            "GS_ACCESS_KEY_ID": self.gs_access_key_id,
            "GS_SECRET_ACCESS_KEY": self.gs_secret_access_key,
            "AZURE_STORAGE_ACCOUNT": self.azure_storage_account,
            "AZURE_STORAGE_ACCESS_KEY": self.azure_storage_access_key,
            "AZURE_STORAGE_SAS_TOKEN": self.azure_storage_sas_token,
            # Measured to apply to `/vsiaz/` and `/vsiadls/` alike: with it set,
            # both skip the instance-metadata credential lookup.
            "AZURE_NO_SIGN_REQUEST": "YES" if self.azure_no_sign_request else None,
            "GDAL_HTTP_MAX_RETRY": self.http_max_retry,
            "GDAL_HTTP_RETRY_DELAY": self.http_retry_delay,
            "GDAL_HTTP_TIMEOUT": self.http_timeout,
            "CPL_VSIL_CURL_CACHE_SIZE": self.curl_cache_size,
        }
        out: dict[str, str] = {k: str(v) for k, v in mapping.items() if v is not None}
        if self.vsicurl_tuning:
            # Fast-read preset: never clobber an explicit scalar field the user
            # already set; `extra` (applied last below) still overrides everything.
            for key, value in _VSICURL_FAST_READ_KNOBS.items():
                out.setdefault(key, value)
        if self.aws_no_sign_request:
            out["AWS_NO_SIGN_REQUEST"] = "YES"
        if self.aws_request_payer:
            out["AWS_REQUEST_PAYER"] = "requester"
        if self.aws_virtual_hosting is not None:
            # Path-style ("FALSE") vs virtual-hosted ("TRUE") S3 addressing.
            # Path-style avoids the unfollowed 301 PermanentRedirect GDAL hits on
            # the data-chunk GET for some buckets (e.g. us-east-1 NWM), which
            # otherwise reads 0 bytes and surfaces as silent zeros (#560).
            out["AWS_VIRTUAL_HOSTING"] = "TRUE" if self.aws_virtual_hosting else "FALSE"
        if self.vsi_cache is not None:
            out["VSI_CACHE"] = "TRUE" if self.vsi_cache else "FALSE"
        out.update({k: str(v) for k, v in self.extra.items()})
        return out

    def __enter__(self) -> CloudConfig:
        """Enter the context and apply the GDAL config options.

        A store's credentials, endpoint and request-shape options
        (:data:`_PATH_SCOPED_KEYS`) are applied per-bucket via
        `gdal.SetPathSpecificOption`, so GDAL's VSICurl worker threads — which
        fetch the byte-ranges of a large read and do **not** inherit thread-local
        config — see them. The remaining transport knobs stay thread-local.

        When no bucket can be derived (a local `path`, or `path` unset), the
        options stay thread-local and the credential subset is also recorded on
        a thread-local stack for :func:`ambient_store_config` to re-scope later.
        Nothing is written to GDAL's process-global path table in that case.
        Publishing to the whole handler would make the workers see the
        credentials, but one slot per key is shared by the entire process: two
        concurrent pathless blocks cross-wire, and a block that exits first
        restores its own secret into a sibling still running.

        Note:
            GDAL merges path-specific scopes **per key** rather than shadowing
            them wholesale — a longer prefix that lacks the requested key falls
            through to a shorter one. A bucket scope therefore does not mask
            every value a broader scope holds, which is the second reason the
            handler-wide route is not taken.

        Note:
            With a **custom** `AWS_S3_ENDPOINT`/`AWS_ENDPOINT_URL`, the whole
            routing subset (endpoint host, virtual-hosting, http/https, region)
            is also copied **thread-local** on top of the bucket scope, because
            GDAL's region-discovery reads `CPLGetConfigOption`, not the
            bucket-scoped table, and would otherwise probe real AWS and 403
            (#1338), and **process-global** as well, because the thread-local copy
            reached only the entering thread while GDAL fans a large read out over
            its own warp, translate and decode workers — which then probed real
            AWS and 403'd (#1345). Only that subset travels — never a credential,
            which stays bucket-scoped — and only when the block is aimed at an
            object store: a `path=` naming a local file or a `/vsicurl/` asset
            publishes nothing. A deferring `ambient_store_config` re-scope skips
            both copies, so it cannot outrank a deliberate block's endpoint.

            The accepted cost, and it is the real limit of this design: while the
            block is open, a read of a *different* store **on any thread** that
            lacks its own `path=` scope inherits this routing (endpoint, TLS mode
            and region). Under nesting that "different store" can be a
            legitimately-scoped **outer** bucket, whose region-discovery follows
            the innermost open block even though its credentialed GET still reads
            its own bucket scope. Pass `path=` for that store (a bucket scope
            overrides it for everything but region-discovery) if the two must
            differ, and do not rely on two different endpoints being open
            concurrently: the process has one slot per key, so the later writer
            wins for both.

        Returns:
            CloudConfig: This same object, so `with CloudConfig(...) as cfg:`
            binds the config whose options are now live.

        Note:
            Two further limits of the process-global routing window. A routing key
            the caller changes with `gdal.SetConfigOption` *inside* a read is
            discarded when that read ends: the saved original is reasserted, not the
            caller's newer value. And `_ENDPOINT_ROUTING_KEYS` is the AWS/S3 set, so
            a `path=` naming a GCS or Azure store still publishes those AWS keys when
            the config carries a custom `AWS_S3_ENDPOINT`; they are inert for a
            `/vsigs/` or `/vsiaz/` read but they are visible process-wide.

        Warning:
            With a bucket-yielding `path=`, this writes into GDAL's
            **process-global** path-option table, which every thread shares — the
            property that lets the VSICurl workers read it. The entry is popped on
            exit and nested blocks restore what they shadowed, but two threads
            opening the *same* bucket with *different* credentials at once will
            collide. A pathless block writes nothing global.

        See Also:
            CloudConfig.__exit__: Restores the previous values and pops every
                path-specific option this pushed.
            ambient_store_config: Re-scopes what a pathless entry recorded onto
                the paths an operation is about to read.
        """
        cfg = self.as_gdal_config()
        prefixes = self._bucket_prefixes()
        scoped = {key: value for key, value in cfg.items() if key in _PATH_SCOPED_KEYS}
        thread_local = cfg
        pushed: list[tuple[str, str, _PathOption]] = []
        ambient_stack: list[dict[str, str]] | None = None
        ambient_record: dict[str, str] | None = None
        global_record: dict[str, str] | None = None
        scoped_records: list[tuple[str, dict[str, str]]] | None = None
        scoped_entries: list[tuple[str, dict[str, str]]] | None = None
        try:
            # First, and recorded before anything else is mutated, so the
            # rollback below can undo it whatever fails after.
            global_record = _push_global_routing(
                _routing_global(cfg, self._read_scoped, self._defer, prefixes)
            )
            if prefixes:
                # A bucket is the narrowest scope, so the credentials move there
                # wholesale rather than also sitting in thread-local storage. The
                # one exception is a custom endpoint's routing subset, which
                # `_routing_thread_local` returns to keep thread-local too so
                # region-discovery sees it (#1338); it returns `{}` for a deferring
                # re-scope, never a credential.
                thread_local = {
                    key: value for key, value in cfg.items() if key not in scoped
                }
                thread_local.update(
                    _routing_thread_local(cfg, scoped, self._defer, self._read_scoped)
                )
            elif scoped and self.path is None:
                # No bucket to key on *because the caller never named one*. A
                # config that was given a `path=` and simply could not derive a
                # bucket from it -- a `/vsicurl/` asset, a signer's env attached
                # to a local file -- is not an ambient block: recording it let a
                # signed read's credentials be captured by any unrelated dataset
                # opened during that read. Publishing to the whole handler
                # (`/vsis3/`) would make the workers see these credentials, but
                # that table is process-global with one slot per key: two
                # concurrent blocks carrying different credentials cross-wire,
                # and a block that exits first restores its own secret into a
                # sibling still running. Record the config for the duration of
                # the block instead, so an operation that *does* know its paths
                # can re-scope it per bucket -- see `ambient_store_config`.
                ambient_stack = _ambient_stack()
                ambient_record = dict(scoped)
                ambient_stack.append(ambient_record)
            if prefixes and scoped:
                # What this block scoped, per bucket, so a dataset opened on this
                # thread from one of these buckets can capture the config aimed at
                # it and re-install it on later reads (#1345). A caller who named a
                # `path=` records nothing ambiently, and without this there would be
                # nothing for such a dataset to carry.
                scoped_records = _scoped_records()
                scoped_entries = [(prefix, dict(scoped)) for prefix in prefixes]
                scoped_records.extend(scoped_entries)
            for prefix in prefixes:
                # The push and its bookkeeping are one step inside the lock, so
                # an async exception cannot strand a value in the global table
                # with nothing tracking it.
                _push_path_option(prefix, scoped, pushed, only_if_absent=self._defer)
            saved = _open_layer(thread_local)
        except BaseException:
            # __enter__ raising means __exit__ never runs, so unwind here or a
            # pushed secret is stranded in GDAL's process-global path state.
            for prefix, key, option in reversed(pushed):
                _pop_path_option(prefix, key, option)
            _drop_ambient(ambient_stack, ambient_record)
            _drop_scoped_records(scoped_records, scoped_entries)
            _pop_global_routing(global_record)
            raise
        self._entries.append(
            _Entry(
                saved,
                pushed,
                ambient_stack,
                ambient_record,
                threading.get_ident(),
                global_record,
                scoped_records,
                scoped_entries,
            )
        )
        logger.debug(
            "CloudConfig entered: %d thread-local, %d bucket-scoped across %d "
            "prefix(es), %d recorded for ambient re-scoping",
            len(thread_local),
            len(pushed),
            len(prefixes),
            len(ambient_record or ()),
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit this thread's innermost active entry, restoring what it changed.

        Pops the innermost entry opened *by the calling thread* and unwinds only
        that one: its
        thread-local context, the path-specific options it pushed (in reverse
        push order, restoring whatever each shadowed), and its ambient record if
        it made one. An outer entry of the same config is left untouched, which
        is what makes re-entering one instance safe.

        Args:
            exc_type: Exception class propagating out of the block, or `None`.
            exc_val: The exception instance, or `None`.
            exc_tb: The traceback, or `None`.

        Returns:
            None: Never a true value, so an exception raised inside the block propagates.

        Examples:
            - The outer block closes first. The inner one keeps its region, and nothing
              is left when both are closed:
                ```python
                >>> from osgeo import gdal
                >>> from pyramids.base.remote import CloudConfig
                >>> outer = CloudConfig(aws_region="eu-west-1").__enter__()
                >>> inner = CloudConfig(aws_region="us-east-1").__enter__()
                >>> outer.__exit__(None, None, None)
                >>> gdal.GetThreadLocalConfigOption("AWS_REGION")
                'us-east-1'
                >>> inner.__exit__(None, None, None)
                >>> print(gdal.GetThreadLocalConfigOption("AWS_REGION"))
                None

                ```

        Note:
            An exit with no entry of this thread's own is a no-op rather than an
            error. A doubled or unbalanced close is the finalizer case this
            design is built around, and raising there would destroy whatever
            exception was already in flight.

        See Also:
            CloudConfig.__enter__: Records the entry this unwinds.
        """
        # The innermost entry *this thread* opened, not simply the last one: the
        # list is shared across threads, so popping the end unwound a sibling
        # thread's entry, and stripped the options of a block still running there.
        current = threading.get_ident()
        index = next(
            (
                position
                for position in range(len(self._entries) - 1, -1, -1)
                if self._entries[position].thread == current
            ),
            None,
        )
        if index is None:
            # Exiting from a thread that never entered: a finalizer running on
            # someone else's thread. Only an entry whose owner has *finished*
            # may be unwound -- taking a live thread's entry stripped the
            # credentials out from under its read and left its own exit popping
            # a stranger's entry, or raising `IndexError` into user code.
            alive = {
                thread.ident for thread in threading.enumerate() if thread.is_alive()
            }
            index = next(
                (
                    position
                    for position, candidate in enumerate(self._entries)
                    if candidate.thread not in alive
                ),
                None,
            )
            if index is None:
                # Every outstanding entry belongs to a running thread. Leaving
                # them is the lesser evil: each owner still unwinds its own on
                # exit, whereas unwinding here corrupts a read in progress.
                return
        entry = self._entries.pop(index)
        own_thread = entry.thread == current
        try:
            # The options are thread-local, so only the thread that set them can
            # restore them. A finalizer running elsewhere would otherwise write this
            # entry's saved values over whatever that thread is doing.
            if own_thread:
                _close_layer(entry.saved)
        finally:
            # In a `finally` so a raising config-restore cannot skip the pop and
            # strand a per-bucket secret in GDAL's process-global path state --
            # the exit-path mirror of the __enter__ rollback. Both of these are
            # process-global or identity-keyed, so each is safe from any thread.
            for prefix, key, option in reversed(entry.pushed):
                _pop_path_option(prefix, key, option)
            _drop_ambient(entry.ambient_stack, entry.ambient_record)
            _drop_scoped_records(entry.scoped_records, entry.scoped_entries)
            _pop_global_routing(entry.global_routing)
        logger.debug("CloudConfig exited")

    def _bucket_prefixes(self) -> list[str]:
        """Distinct object-store prefixes across :attr:`path` (order-preserving)."""
        if self.path is None:
            return []
        paths = [self.path] if isinstance(self.path, str) else list(self.path)
        prefixes: list[str] = []
        for one in paths:
            prefix = _bucket_prefix(str(one))
            if prefix is not None and prefix not in prefixes:
                prefixes.append(prefix)
        return prefixes


def _read_scope(config: CloudConfig) -> CloudConfig:
    """Mark `config` as wrapping one GDAL operation, so it may publish routing.

    `_read_scoped` is not an `__init__` parameter -- it is internal bookkeeping, not
    part of the public `CloudConfig` surface -- so it is set here instead, the same way
    `_deferring` sets `_defer`.

    Args:
        config: The config about to be entered by an internal helper.

    Returns:
        CloudConfig: The same object, marked read-scoped.
    """
    config._read_scoped = True
    return config


def _deferring(config: CloudConfig, defer: bool) -> CloudConfig:
    """Mark `config` as a gap-filling re-scope when `defer` is set.

    `_defer` is not an `__init__` parameter -- it is internal bookkeeping, not
    part of the public `CloudConfig` surface -- so it is set here instead.

    Args:
        config: The config about to be entered.
        defer: Whether it should leave alone keys, and credential families, the
            bucket already carries from an explicit block.

    Returns:
        CloudConfig: The same object, for use inline.
    """
    config._defer = defer
    return config


def cloud_config_from_env(
    env: Mapping[str, str] | None,
    path: str | Sequence[str] | None = None,
    *,
    defer: bool = False,
) -> AbstractContextManager[Any]:
    """Return a context manager installing a GDAL config mapping, or a no-op.

    The mapping-taking sibling of :func:`signer_cloud_config`, for call sites
    that have already resolved a signer's `gdal_env()` (e.g. a
    :class:`~pyramids.dataset.collection.DatasetCollection` that persists the
    env and re-installs it around every lazy read).

    Args:
        env: A GDAL config mapping, or `None` / empty for no config.
        path: The `/vsi*` path or URL the config scopes to, or a sequence of
            them. Without a bucket the options stay thread-local.
        defer: Leave alone any key — and any key of its credential family — that
            the bucket already carries from an explicit block. Used when the
            config was captured implicitly, so it fills gaps rather than
            outranking a narrower deliberate choice.

    Returns:
        A :class:`contextlib.nullcontext` when `env` is falsy, otherwise a
        :class:`CloudConfig` seeded with a copy of `env`.

    Examples:
        - An empty / `None` mapping yields a no-op context manager:
            ```python
            >>> from pyramids.base.remote import cloud_config_from_env
            >>> from contextlib import nullcontext
            >>> isinstance(cloud_config_from_env(None), nullcontext)
            True
            >>> isinstance(cloud_config_from_env({}), nullcontext)
            True

            ```
        - A non-empty mapping yields a CloudConfig carrying it:
            ```python
            >>> cloud_config_from_env({"AWS_REQUEST_PAYER": "requester"}).as_gdal_config()
            {'AWS_REQUEST_PAYER': 'requester'}

            ```
    """
    return (
        _read_scope(_deferring(CloudConfig(extra=dict(env), path=path), defer))
        if env
        else nullcontext()
    )


def signer_cloud_config(signer: Any, path: str | Sequence[str] | None = None) -> Any:
    """Return a context manager installing a signer's GDAL config, or a no-op.

    This is the one place the "apply a signer's `gdal_env()` for the duration
    of a GDAL operation" rule lives. It is shared by
    :func:`pyramids.stac.load_asset` and the :mod:`pyramids.dataset.merge`
    helpers so they install signer credentials identically.

    Args:
        signer: An object exposing `gdal_env() -> dict[str, str]` (e.g. a
            :class:`pyramids.stac.signers.Signer`), or `None`.

    Returns:
        A :class:`contextlib.nullcontext` when `signer` is `None` (no GDAL
        config installed, behaviour unchanged), otherwise a :class:`CloudConfig`
        seeded with `signer.gdal_env()`.

    Examples:
        - A `None` signer yields a no-op context manager:
            ```python
            >>> from pyramids.base.remote import signer_cloud_config
            >>> from contextlib import nullcontext
            >>> isinstance(signer_cloud_config(None), nullcontext)
            True

            ```
        - A signer yields a CloudConfig carrying its `gdal_env()`:
            ```python
            >>> class _S:
            ...     def gdal_env(self):
            ...         return {"AWS_REQUEST_PAYER": "requester"}
            >>> signer_cloud_config(_S()).as_gdal_config()
            {'AWS_REQUEST_PAYER': 'requester'}

            ```
    """
    return (
        nullcontext()
        if signer is None
        else _read_scope(CloudConfig(extra=signer.gdal_env(), path=path))
    )


_REQUESTER_PAYS_ACK_ENV = "PYRAMIDS_REQUESTER_PAYS_ACK"

_REQUESTER_PAYS_GDAL_KNOBS: dict[str, str] = {
    **remote_read_preset(),
    # Open with a GET instead of a HEAD. GDAL 3.13 already opens `/vsis3/` files that way, so this
    # changes only `/vsicurl/` reads.
    "CPL_VSIL_CURL_USE_HEAD": "NO",
}
"""GDAL knobs paired with Requester-Pays reads to trim extra billable calls."""


def requester_pays_kwargs() -> dict[str, str]:
    """Return the boto3/botocore kwarg that opts a call into Requester-Pays.

    AWS Requester-Pays has no global client toggle — the ``RequestPayer``
    parameter must be supplied on each operation. Splat this into a boto3
    call (e.g. ``s3.get_object(Bucket=..., Key=..., **requester_pays_kwargs())``).

    Returns:
        ``{"RequestPayer": "requester"}``.

    Examples:
        - Acknowledge charges on a single boto3 operation:
            ```python
            >>> from pyramids.base.remote import requester_pays_kwargs
            >>> requester_pays_kwargs()
            {'RequestPayer': 'requester'}

            ```
    """
    return {"RequestPayer": "requester"}


def s3fs_requester_pays_kwargs(region: str | None = None) -> dict[str, Any]:
    """Return fsspec/s3fs constructor kwargs for Requester-Pays reads.

    Use for cloud Zarr readers that take ``storage_options=...``, or a direct
    :class:`s3fs.S3FileSystem` whose bucket is Requester-Pays. Anonymous access
    is disabled (AWS rejects anonymous Requester-Pays requests).

    Args:
        region: AWS region of the bucket. When given, pins
            ``client_kwargs={"region_name": region}`` to avoid cross-region
            egress (Requester-Pays bills per byte, so wrong-region is costly).

    Returns:
        A mapping with ``requester_pays=True`` and ``anon=False`` (plus
        ``client_kwargs`` when ``region`` is given).

    Examples:
        - Default kwargs opt in and forbid anonymous access:
            ```python
            >>> from pyramids.base.remote import s3fs_requester_pays_kwargs
            >>> s3fs_requester_pays_kwargs()
            {'requester_pays': True, 'anon': False}

            ```
        - Pinning a region adds the boto3 client kwargs:
            ```python
            >>> s3fs_requester_pays_kwargs(region="us-west-2")["client_kwargs"]
            {'region_name': 'us-west-2'}

            ```
    """
    out: dict[str, Any] = {"requester_pays": True, "anon": False}
    if region is not None:
        out["client_kwargs"] = {"region_name": region}
    return out


@contextmanager
def RequesterPays(
    *,
    region: str | None = None,
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    aws_session_token: str | None = None,
    ack_charges: bool = False,
) -> Iterator[CloudConfig]:
    """Enable AWS Requester-Pays GDAL reads for the duration of a block.

    A thin, named alias over :class:`CloudConfig` that sets
    ``AWS_REQUEST_PAYER=requester`` plus the standard cloud-read knobs
    (``GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR``, ``CPL_VSIL_CURL_USE_HEAD=NO``,
    ``GDAL_HTTP_MULTIPLEX=YES``, ``GDAL_HTTP_VERSION=2``) so
    :meth:`pyramids.dataset.Dataset.read_file` reads from Requester-Pays buckets
    such as ``s3://usgs-landsat`` or ``s3://sentinel-1-grd``. For direct boto3 /
    s3fs use, splat :func:`requester_pays_kwargs` / :func:`s3fs_requester_pays_kwargs`.

    Args:
        region: AWS region of the bucket. Pin it for non-us-east-1 buckets to
            avoid the most expensive mistake — cross-region egress (these
            buckets bill per byte).
        aws_access_key_id: Optional explicit AWS access key id.
        aws_secret_access_key: Optional explicit AWS secret key.
        aws_session_token: Optional explicit AWS session token.
        ack_charges: Set ``True`` to silence the cost-surprise warning;
            ``PYRAMIDS_REQUESTER_PAYS_ACK=1`` does the same process-wide.

    Yields:
        The :class:`CloudConfig` in effect for the block.

    Warns:
        UserWarning: On entry, unless ``ack_charges`` is ``True`` or
            ``PYRAMIDS_REQUESTER_PAYS_ACK=1`` — Requester-Pays bills the reader.

    Examples:
        - Read a Requester-Pays asset, acknowledging charges:
            ```python
            >>> from pyramids.base.remote import RequesterPays  # doctest: +SKIP
            >>> with RequesterPays(region="us-west-2", ack_charges=True) as cfg:
            ...     cfg.as_gdal_config()["AWS_REQUEST_PAYER"]
            'requester'

            ```
    """
    if not ack_charges and os.environ.get(_REQUESTER_PAYS_ACK_ENV) != "1":
        warnings.warn(
            "Requester-Pays is enabled: you will be billed per byte and per "
            "request for transfers from this bucket. Pass ack_charges=True or "
            f"set {_REQUESTER_PAYS_ACK_ENV}=1 to silence.",
            UserWarning,
            stacklevel=2,
        )
    cfg = CloudConfig(
        aws_request_payer=True,
        aws_region=region,
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        aws_session_token=aws_session_token,
        extra=dict(_REQUESTER_PAYS_GDAL_KNOBS),
    )
    with cfg:
        yield cfg
