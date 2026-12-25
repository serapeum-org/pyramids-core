"""Detect a downloaded resource's real format and open it with the right reader.

CKAN portals (HDX is one) serve heterogeneous resources whose declared ``format``
field lies often enough that you must sniff the actual bytes: a resource declared
`CSV` may really be a `.shp.zip`. :func:`sniff_format` classifies a file by its
magic bytes first, then its extension; :func:`load_resource` dispatches to the
matching pyramids/pandas reader and returns the most natural object:

- vector (`.shp` / `.gpkg` / GeoJSON) -> :class:`~pyramids.feature.FeatureCollection`
- tabular CSV -> :class:`pandas.DataFrame`
- raster GeoTIFF / GRIB -> :class:`~pyramids.dataset.Dataset`
- NetCDF -> :class:`~pyramids.netcdf.NetCDF`
- Parquet -> :class:`~pyramids.feature.FeatureCollection` when it carries a GeoParquet
  `geo` key, otherwise a :class:`pandas.DataFrame`
- ZIP -> the single contained data file (re-dispatched), or the extraction dir
- anything unrecognised -> raw :class:`bytes`

Detection uses magic bytes + extension only — no `python-magic` dependency. The
CKAN/HDX API client itself stays in the consumer; this module is the generic
format-detection + dispatch primitive.

Detection itself lives in :mod:`pyramids._resource`, which both public readers
share, so add a new *format* to `_resource._EXT_TO_FORMAT` / `_MAGIC_TO_FORMAT`.
The tables that remain here are *dispatch policy*, not detection: which tokens
this module can honour, and which archive members count as the one to load.
"""

from __future__ import annotations

import tarfile
import warnings
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from pyramids import _io
from pyramids._resource import (
    normalise_format,
    read_tabular,
    sniff_format,
    sniff_magic,
)
from pyramids.base._artifacts import artifact_dir
from pyramids.base._utils import extra_hint, import_pyarrow
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDF

__all__ = ["load_resource", "sniff_format", "sniff_magic"]

_VECTOR_FORMATS = frozenset({"shp", "gpkg", "geojson"})
_TABULAR_FORMATS = frozenset({"csv", "tsv"})
# Every token this dispatcher understands, so an `expected_format=` it cannot
# honour is rejected instead of silently returning raw bytes. Derived from the
# branches below plus the shared detection vocabulary.
_KNOWN_FORMATS = (
    _VECTOR_FORMATS
    | _TABULAR_FORMATS
    | frozenset({"parquet", "nc", "tif", "grib", "zip", "unknown"})
)
# Data extensions a ZIP may wrap and that `_load_archive` re-dispatches to a reader,
# in two tiers. Both are listed rather than derived from `_EXT_TO_FORMAT`,
# because this is a dispatch policy rather than a detection vocabulary.
#
# The tiers exist because "exactly one primary member" is ambiguous when an
# archive ships data plus a tabular sidecar. A zip of `grid.tif` + `meta.tsv`
# must resolve to the raster, but a zip holding only `table.tsv` should still
# load that table. So geospatial members are considered first, and the tabular
# tier is consulted only when the archive contains no geospatial member at all.
_PRIMARY_EXTS = frozenset(
    {
        ".shp",
        ".gpkg",
        ".geojson",
        ".json",
        ".csv",
        ".parquet",
        ".pq",
        ".tif",
        ".tiff",
        ".nc",
        ".nc4",
        ".cdf",
        ".grib",
        ".grib2",
        ".grb",
        ".grb2",
    }
)
# Tabular formats that count only when nothing in `_PRIMARY_EXTS` is present.
# `.csv` stays in the primary tier for backwards compatibility — it was there
# before the tiering and archives relying on it must keep resolving.
_SECONDARY_EXTS = frozenset({".tsv", ".xlsx", ".xls"})
_PARQUET_EXTRA_HINT = extra_hint(
    "Reading Parquet requires the optional 'pyarrow' dependency.",
    "parquet",
)


def _load_parquet(path: Path) -> FeatureCollection | pd.DataFrame:
    """Open a Parquet file as a FeatureCollection (GeoParquet) or DataFrame.

    Args:
        path: Path to a `.parquet` file.

    Returns:
        A :class:`~pyramids.feature.FeatureCollection` when the file carries a
        GeoParquet `geo` metadata key, otherwise a :class:`pandas.DataFrame`.

    Raises:
        OptionalPackageDoesNotExist: `pyarrow` (the `[parquet]` extra) is
            not installed.
    """
    import_pyarrow(_PARQUET_EXTRA_HINT)
    import pyarrow.parquet as pq  # [parquet] extra, guarded above

    metadata = pq.read_metadata(str(path)).metadata or {}
    if b"geo" in metadata:
        return FeatureCollection.read_parquet(str(path))
    return pd.read_parquet(path)


def _choose_archive_member(members: list[str]) -> tuple[str | None, list[str]]:
    """Pick the member to read, and report the ones left unread.

    Geospatial members are considered first and the tabular tier only when the
    archive holds none, so a `grid.tif` + `meta.tsv` pair resolves to the
    raster while an archive of one `.tsv` still resolves to a frame. A
    shapefile set wins outright because its sidecars are not separate members
    in any meaningful sense.

    Args:
        members: Member names held by the archive.

    Returns:
        tuple[str | None, list[str]]: The member to read (`None` when the
            archive holds nothing readable), and the readable members being
            skipped.
    """
    primaries = [m for m in members if Path(m).suffix.lower() in _PRIMARY_EXTS]
    if not primaries:
        primaries = [m for m in members if Path(m).suffix.lower() in _SECONDARY_EXTS]
    shapefiles = [m for m in primaries if m.lower().endswith(".shp")]
    candidates = sorted(shapefiles) if shapefiles else sorted(primaries)
    target = candidates[0] if candidates else None
    return target, candidates[1:]


def _extract_archive(path: Path, dest: Path, kind: str) -> list[str]:
    """Extract `path` into `dest` and return the member names it held.

    Args:
        path: The archive to extract.
        dest: Directory to extract into.
        kind: Archive kind from `pyramids._io._infer_archive_kind` --
            `"zip"`, `"tar"` or `"gzip"`.

    Returns:
        list[str]: Member names, relative to `dest`.
    """
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if not n.endswith("/")]
            archive.extractall(dest)
    elif kind == "tar":
        with tarfile.open(path) as archive:
            members = [m.name for m in archive.getmembers() if m.isfile()]
            # `filter="data"` refuses absolute paths, `..` traversal and special
            # files -- a tar is attacker-controlled input here.
            archive.extractall(dest, filter="data")
    else:
        # A gzip stream holds exactly one file, named by stripping the `.gz`.
        inner = dest / Path(path.name[: -len(".gz")]).name
        _io.extract_from_gz(path, inner)
        members = [inner.name]
    return members


def _load_archive(path: Path, extract_to: Path | None, kind: str) -> Any:
    """Extract an archive and load the member that represents it.

    Shares the archive vocabulary with `pyramids._io`, so every container
    `read_resource` handles resolves here too -- the tar family used to fall
    through to the unrecognised-format branch and come back as raw bytes while
    `read_resource` returned an object for the same file (#1952).

    Args:
        path: Path to the archive.
        extract_to: Directory to extract into; when `None` a directory under
            the process-scoped artefact root is used (reclaimed at interpreter
            exit).
        kind: Archive kind from `pyramids._io._infer_archive_kind`.

    Returns:
        The loaded resource, re-dispatched through `load_resource`. When the
        archive holds no readable member there is nothing to read, so the
        extraction directory `Path` is returned instead.

    Warns:
        UserWarning: The archive holds several readable members; the first is
            read and the rest are named, so data is never dropped in silence.
    """
    # `artifact_dir()` rather than a bare `tempfile.mkdtemp()`: the extracted
    # files must outlive this call (GDAL/geopandas read them lazily, so a
    # `TemporaryDirectory` would delete them mid-read), but an untracked mkdtemp
    # is never reclaimed — every load_resource(<archive>) leaked one. The shared
    # artefact root is swept by an atexit hook.
    dest = Path(extract_to) if extract_to is not None else Path(artifact_dir())
    members = _extract_archive(path, dest, kind)
    target, skipped = _choose_archive_member(members)
    if skipped:
        warnings.warn(
            f"{path.name} holds {len(skipped) + 1} readable members; reading "
            f"{target!r}. Not read: {', '.join(repr(m) for m in skipped)}. "
            "Extract the archive and read a member directly to choose another.",
            UserWarning,
            stacklevel=3,
        )
    return load_resource(dest / target) if target is not None else dest


def load_resource(
    path: str | Path,
    *,
    expected_format: str | None = None,
    extract_to: str | Path | None = None,
) -> Any:
    """Read a downloaded resource by its detected (or declared) format.

    Detection priority: an explicit `expected_format` override, otherwise
    :func:`sniff_format`. ZIP files are inspected for a single primary data
    member (a `.shp` set, or one `.gpkg` / `.tif` / `.nc` / `.csv` /
    `.parquet` / GeoJSON) and the dispatch re-runs on it; ZIPs without a clear
    primary are extracted and the directory path is returned.

    Args:
        path: Path to the downloaded resource.
        expected_format: Optional format override (one of the
            :func:`sniff_format` tokens); skips sniffing when given. Use it when
            the name carries no usable extension — a portal download named by id
            — since the override is forwarded to the reader rather than
            re-derived from the suffix.
        extract_to: Directory to extract a ZIP into. When `None` a directory
            under the process-scoped artefact root is used, which is swept at
            interpreter exit rather than left behind.

    Returns:
        The most natural object for the format: a
        :class:`~pyramids.feature.FeatureCollection` for vector data, a
        :class:`pandas.DataFrame` for CSV / non-geo Parquet, a
        :class:`~pyramids.dataset.Dataset` for GeoTIFF / GRIB, a
        :class:`~pyramids.netcdf.NetCDF` for NetCDF, the contained resource (or
        directory :class:`~pathlib.Path`) for a ZIP, or raw :class:`bytes` for
        an unrecognised format.

    Raises:
        OptionalPackageDoesNotExist: A Parquet resource is read without the
            `[parquet]` extra installed.
        ValueError: A tabular resource whose format cannot be determined from
            `expected_format`, its suffix, or its magic bytes.

    Examples:
        - Load a GeoTIFF resource as a Dataset:
            ```python
            >>> from pyramids.io import load_resource
            >>> ds = load_resource("tests/data/geotiff/era5_land_monthly_averaged.tif")
            >>> ds.band_count
            9

            ```
        - Force a format with `expected_format` (skips sniffing):
            ```python
            >>> nc = load_resource(
            ...     "tests/data/netcdf/cf__6v__1d2-2d4__geog__y-asc.nc",
            ...     expected_format="nc",
            ... )
            >>> "precipitation" in " ".join(nc.variable_names).lower() or len(nc.variable_names) > 0
            True

            ```
    """
    p = Path(path)
    # Normalise the caller's label: portals publish "CSV" / "GeoJSON" / ".csv",
    # and an unnormalised value used to miss every branch below and fall through
    # to the raw-bytes default — a silent wrong return type on the documented
    # extension-less path. An unrecognised label is rejected outright rather than
    # degraded to bytes.
    declared = normalise_format(expected_format)
    if declared is not None and declared not in _KNOWN_FORMATS:
        raise ValueError(
            f"unknown expected_format {expected_format!r}; expected one of "
            f"{sorted(_KNOWN_FORMATS)} (case-insensitive), or omit it to sniff."
        )
    fmt = declared or sniff_format(p)
    # Archives are classified by the shared `_io` vocabulary rather than by
    # `sniff_format`, which only ever knew `.zip` -- the tar family sniffed as
    # `"unknown"` and fell through to raw bytes (#1952). An explicit
    # `expected_format` naming a real format still wins.
    archive_kind = (
        _io._infer_archive_kind(p.name)
        if declared in (None, "zip", "unknown") and p.is_file()
        else None
    )

    if fmt in _VECTOR_FORMATS:
        result: Any = FeatureCollection.read_file(str(p))
    elif fmt in _TABULAR_FORMATS:
        # Shared tabular reader, so `.tsv` works here too rather than falling
        # through to raw bytes as it did while this module carried its own
        # dispatch table. `fmt` is forwarded so an explicit `expected_format=`
        # still wins on a resource whose name has no usable extension.
        result = read_tabular(p, fmt=fmt)
    elif fmt == "parquet":
        result = _load_parquet(p)
    elif fmt == "nc":
        result = NetCDF.read_file(str(p))
    elif fmt in ("tif", "grib"):
        result = Dataset.read_file(str(p))
    elif archive_kind is not None:
        result = _load_archive(
            p, Path(extract_to) if extract_to is not None else None, archive_kind
        )
    else:
        result = p.read_bytes()
    return result
