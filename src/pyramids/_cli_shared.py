"""Shared helpers for the `pyramids` CLI command groups.

The top-level CLI (:mod:`pyramids.cli`) and the per-domain command groups
(:mod:`pyramids.cli_vector`, :mod:`pyramids.cli_netcdf`, …) all need the same
few primitives: the overwrite guard, the JSON non-finite scrubber, the
quiet-aware informational printer, the `KEY=VALUE` splitter, and the help sentences that read the same on
every verb (`HELP_*`). They live here — in a module that imports nothing from the
CLI package — so the groups can share them without creating an import cycle with
:mod:`pyramids.cli`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from types import TracebackType
from typing import Any, TextIO

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.base._timeseries import (
    DEFAULT_HARMONIC_PERIOD,
    DEFAULT_MANN_KENDALL_ALPHA,
)

OUTPUT_FORMATS = ("text", "json", "csv", "table")

# Help prose that means the same on every verb that uses it. A sentence that says what one verb does
# stays in that verb's module. `tests/guards/test_cli_shared_home.py` keeps the two apart.
HELP_OVERWRITE = "replace the output if it already exists"
HELP_JSON = "emit JSON"
HELP_DRIVER = "OGR driver (default: inferred from extension)"
HELP_LAYER = "layer name/index for multi-layer sources"
HELP_BAND = "0-based band index"
HELP_VAR = "variable to act on; needed only when there are several"
HELP_VAR_OVER_TIME = "variable to act on (default: every one with a time axis)"
HELP_RESAMPLING = "resampling method"
HELP_INTERPOLATION = "interpolation method (default: linear)"
HELP_SKIPNA = "exclude missing values from the reduction (default: on)"
HELP_MAX_GAP = "maximum number of consecutive gaps to fill (default: no limit)"
HELP_DPI = "output DPI (default: 150)"
HELP_SIGNIFICANCE = (
    f"two-sided significance level (default: {DEFAULT_MANN_KENDALL_ALPHA:g})"
)
HELP_PERIOD_DAYS = f"fundamental period in days (default: {DEFAULT_HARMONIC_PERIOD:g})"
HELP_SRC_RASTER = "source raster path"
HELP_INSPECT_RASTER = "raster path to inspect"
HELP_SRC_VECTOR = "source vector path"
HELP_SRC_NETCDF = "NetCDF path"
HELP_MESH = "UGRID NetCDF path"
HELP_SRC_MESH = "source UGRID NetCDF path"
HELP_DST_RASTER = "destination raster path"
HELP_DST_VECTOR = "destination vector path"
HELP_DST_IMAGE = "destination image path"
HELP_DST_NETCDF = "destination NetCDF path"
HELP_DST_MESH = "destination UGRID NetCDF path"
HELP_DST_KEEPS_NETCDF = "destination path (.nc keeps it a NetCDF)"
HELP_DST_KEEPS_MESH = "destination mesh path (.nc keeps it a UGRID NetCDF)"


@contextlib.contextmanager
def needs_lazy_backend() -> Iterator[None]:
    """Remap a missing-backend ``ImportError`` to a clean ``ValueError``.

    The kerchunk / multi-file / Zarr readers and writers import ``zarr`` / ``kerchunk``,
    which ship with the ``pyramids-lazy`` backend; their absence raises a raw
    ``ImportError``, which :func:`pyramids.cli.main` does not catch — it would surface as
    the internal-bug "unexpected failure" branch. Wrapping the call turns that into a clean
    user error naming the package to install.

    Yields:
        None: Control returns to the wrapped block.

    Raises:
        ValueError: A ``pyramids-lazy`` dependency (``zarr`` / ``kerchunk``) is not
            installed.
    """
    try:
        yield
    except OptionalPackageDoesNotExist as exc:
        # Pass the seam's own message through. It already names the distribution that provides the
        # backend and how to install it; replacing it with an extras hint hands the user advice
        # that cannot fix the problem (the extras install the stack, not the backend).
        raise ValueError(str(exc)) from exc
    except ImportError as exc:
        raise ValueError(
            "this command needs the pyramids-lazy backend (zarr/kerchunk); install it "
            "with `pip install pyramids-lazy`"
        ) from exc


@contextlib.contextmanager
def needs_parquet_extra() -> Iterator[None]:
    """Remap a missing-``[parquet]`` ``ImportError`` to a clean ``ValueError``.

    Writing Parquet imports ``pyarrow`` from the optional ``[parquet]`` extra; its
    absence raises a raw ``ImportError`` that :func:`pyramids.cli.main` does not catch.
    Wrapping the call turns it into a clean user error naming the extra to install.

    Yields:
        None: Control returns to the wrapped block.

    Raises:
        ValueError: ``pyarrow`` (the ``[parquet]`` extra) is not installed.
    """
    try:
        yield
    except OptionalPackageDoesNotExist as exc:
        # Pass the seam's own message through. It already names the distribution that provides the
        # backend and how to install it; replacing it with an extras hint hands the user advice
        # that cannot fix the problem (the extras install the stack, not the backend).
        raise ValueError(str(exc)) from exc
    except ImportError as exc:
        raise ValueError(
            "this command needs the optional [parquet] extra (pyarrow); install it "
            "with `pip install pyramids-core[parquet]`"
        ) from exc


def validate_index_pattern(pattern: str, **sample: object) -> None:
    """Validate a per-item filename ``--pattern`` before the write loop runs.

    A per-slice/-window writer formats ``pattern`` with a ``{i}`` index (plus any
    ``sample`` placeholders, e.g. ``{name}``). Two failure modes are caught here, up
    front, so neither surfaces mid-loop:

    - an unknown placeholder would raise a raw ``KeyError`` / ``IndexError`` that
      :func:`pyramids.cli.main` does not catch (it reports "unexpected failure");
    - a pattern with no ``{i}`` formats identically for every item, so the loop would
      silently overwrite every item onto one path and exit 0 with only the last kept.

    Args:
        pattern: The user's ``--pattern`` template.
        **sample: Sample values for the non-index placeholders the writer also binds
            (e.g. ``name="slice"``); ``i`` is always probed and need not be passed.

    Raises:
        ValueError: ``pattern`` uses a placeholder outside ``{i}`` / ``sample``, or it
            does not include ``{i}`` (so items would collide on one path).
    """
    probe = {"i": 0, **sample}
    allowed = ", ".join("{" + key + "}" for key in sorted(probe))
    try:
        first = pattern.format(**probe)
        second = pattern.format(**{**probe, "i": 1})
    except (KeyError, IndexError) as exc:
        raise ValueError(
            f"--pattern {pattern!r} uses an unknown placeholder {exc}; "
            f"available placeholders: {allowed}"
        ) from exc
    if first == second:
        raise ValueError(
            f"--pattern {pattern!r} must include the {{i}} index placeholder so each "
            "item is written to a distinct path"
        )


def split_pair(token: str, flag: str, form: str = "KEY=VALUE") -> tuple[str, str]:
    """Split a `KEY=VALUE` command-line token at its first `=`.

    The value may be empty and may contain `=`. What the value means, and whether an
    empty one makes sense, is up to the command.

    Args:
        token: The token as the user typed it.
        flag: The option it was given to, for the error message.
        form: The shape the option documents, for the error message.

    Returns:
        tuple[str, str]: The text before and after the first `=`.

    Raises:
        ValueError: The token has no `=`, or nothing before it.

    Examples:
        - Only the first `=` separates:
            ```python
            >>> from pyramids._cli_shared import split_pair
            >>> split_pair("units=a=b", "--tag")
            ('units', 'a=b')

            ```
        - A token without `=` names the option and the shape it takes:
            ```python
            >>> split_pair("time", "--index", "DIM=N")
            Traceback (most recent call last):
                ...
            ValueError: --index expects DIM=N, got 'time'

            ```
    """
    key, separator, value = token.partition("=")
    if not (key and separator):
        raise ValueError(f"{flag} expects {form}, got {token!r}")
    return key, value


def check_band(ds: Any, band: int | None) -> None:
    """Refuse a band that a raster does not have.

    Args:
        ds: The raster, with a `band_count`.
        band: The 0-based index from `--band`. `None`, for all bands, is accepted.

    Raises:
        ValueError: The band is negative, or not below the number of bands.

    Examples:
        - A raster with three bands has bands 0, 1 and 2:
            ```python
            >>> import numpy as np
            >>> from pyramids._cli_shared import check_band
            >>> from pyramids.base.georeference import GeoReference
            >>> from pyramids.dataset import Dataset
            >>> grid = GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326)
            >>> ds = Dataset.from_array(np.zeros((3, 2, 2)), geo_ref=grid)
            >>> check_band(ds, 2)
            >>> check_band(ds, 3)
            Traceback (most recent call last):
                ...
            ValueError: band 3 is out of range for a 3-band raster

            ```
    """
    if band is not None and not 0 <= band < ds.band_count:
        raise ValueError(
            f"band {band} is out of range for a {ds.band_count}-band raster"
        )


def check_dpi(dpi: int) -> None:
    """Refuse a resolution that no image can be saved at.

    matplotlib refuses such a value for a figure, but not for an animation, where `0` ends in a
    division by zero and `-1` in the command line of ffmpeg. A command that saves an animation
    calls this before it reads anything.

    Args:
        dpi: The dots per inch from `--dpi`.

    Raises:
        ValueError: `dpi` is zero or negative.

    Examples:
        - The message is the one that matplotlib has for a figure:
            ```python
            >>> from pyramids._cli_shared import check_dpi
            >>> check_dpi(100)
            >>> check_dpi(0)
            Traceback (most recent call last):
                ...
            ValueError: dpi must be positive

            ```
    """
    if dpi <= 0:
        raise ValueError("dpi must be positive")


def require_matching_crs(left: Any, right: Any) -> None:
    """Raise if two layers carry a different CRS.

    Both operands of a two-layer vector op (overlay/set op, spatial join, planar
    distance, ...) must share a coordinate system; combining mismatched ones
    silently produces geometrically meaningless output. Raise a clean ``ValueError``
    telling the user to reproject first. A layer whose CRS is unset on either side
    is left alone (there is nothing to compare).

    Args:
        left: The primary layer (anything exposing a ``crs`` attribute).
        right: The second layer read from ``--other`` / ``--right`` / ``--mask``.

    Raises:
        ValueError: Both layers carry a CRS and the two differ.
    """
    left_crs = getattr(left, "crs", None)
    right_crs = getattr(right, "crs", None)
    if left_crs is not None and right_crs is not None and left_crs != right_crs:
        raise ValueError(
            f"the two layers have different CRS ({left_crs} vs {right_crs}); reproject "
            f"one to match first, e.g. `pyramids vector reproject <src> <out> --crs <epsg>`"
        )


def json_sanitize(obj: Any) -> Any:
    """Recursively convert a structure to strict-JSON-safe values.

    Walks dicts, lists, and tuples; maps non-finite floats (``NaN``/``Infinity``) to
    ``None`` via :func:`json_safe`; and converts numpy scalars/arrays to Python via
    ``tolist``. This must run **before** :func:`json.dumps`, because ``dumps`` never
    calls its ``default=`` hook for floats (``numpy.float64`` is a ``float`` subclass
    the C encoder serialises directly), so a non-finite float would otherwise be
    emitted as a bare ``NaN``/``Infinity`` token that strict consumers (e.g. ``jq``)
    reject.
    """
    if isinstance(obj, dict):
        return {key: json_sanitize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(value) for value in obj]
    if isinstance(obj, bool):
        return obj  # bool is an int subclass; keep it as-is, never scrub
    if isinstance(obj, float):
        return json_safe(obj)
    if type(obj).__module__ == "numpy" and hasattr(obj, "tolist"):
        return json_sanitize(obj.tolist())
    return obj


def resolved_format(args: argparse.Namespace) -> str:
    """Return the output format a command should use: ``text``/``json``/``csv``/``table``.

    The global ``--format`` (stored on ``output_format`` to avoid colliding with a verb-level
    ``--format``) wins; the legacy per-command ``--json`` flag is honored as an alias for
    ``--format json`` (so older scripts keep working). Defaults to ``text``.

    Args:
        args: The parsed arguments (may carry ``output_format`` and/or ``json``).

    Returns:
        str: One of :data:`OUTPUT_FORMATS`.

    Examples:
        - ``--json`` alone (no ``--format``) is treated as ``json``:
            ```python
            >>> import argparse
            >>> from pyramids._cli_shared import resolved_format
            >>> resolved_format(argparse.Namespace(json=True, output_format=None))
            'json'

            ```
        - An explicit ``--format`` wins over the ``--json`` alias:
            ```python
            >>> resolved_format(argparse.Namespace(json=True, output_format="csv"))
            'csv'

            ```
        - Nothing set falls back to ``text``:
            ```python
            >>> resolved_format(argparse.Namespace())
            'text'

            ```
    """
    fmt = getattr(args, "output_format", None)
    if fmt:
        return str(fmt)
    return "json" if getattr(args, "json", False) else "text"


def mark_format_support(parser: argparse.ArgumentParser) -> None:
    """Flag a verb's parser as rendering ``--format csv``/``table`` (not only ``json``).

    Every verb honors ``--format json`` through the ``--json`` bridge, but ``csv``/``table``
    only work on verbs routed through :func:`emit`. Calling this on such a verb's parser sets
    a ``supports_format`` default that the top-level dispatcher checks, so ``--format
    csv``/``table`` on a verb that did *not* call this is rejected with a clear error instead
    of silently printing text.

    Args:
        parser: The subcommand parser whose verb renders csv/table via :func:`emit`.
    """
    parser.set_defaults(supports_format=True)


def _rows_from_payload(payload: Any) -> list[dict[str, Any]]:
    """Normalise a payload into a list of flat records for CSV/table rendering.

    Handles the shapes the CLI actually emits: a list of dicts (returned as-is), a single
    dict of scalars (one row), a dict wrapping exactly one list under a key (its records,
    or a ``value`` column for a scalar list), and a bare list of scalars (a ``value``
    column). Nested values that are not themselves records are JSON-encoded into the cell
    so every field stays a single CSV/table value.

    Args:
        payload: The structure a handler would otherwise ``json.dumps``.

    Returns:
        list[dict[str, Any]]: Flat records, one per output row.
    """
    data = json_sanitize(payload)
    if isinstance(data, Mapping):
        values = list(data.values())
        if (
            len(data) == 1
            and isinstance(values[0], Sequence)
            and not isinstance(values[0], (str, bytes))
        ):
            return _rows_from_payload(values[0])
        return [{key: _scalarise(value) for key, value in data.items()}]
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        rows: list[dict[str, Any]] = []
        for item in data:
            if isinstance(item, Mapping):
                rows.append({key: _scalarise(value) for key, value in item.items()})
            else:
                rows.append({"value": _scalarise(item)})
        return rows
    return [{"value": _scalarise(data)}]


def _scalarise(value: Any) -> Any:
    """Collapse a non-scalar cell to a JSON string so it fits one CSV/table field."""
    if isinstance(value, (Mapping, list, tuple)):
        return json.dumps(value)
    return value


def _ordered_fields(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the union of keys across ``rows`` in first-seen order (stable columns)."""
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def _csv_safe(value: Any) -> Any:
    """Defuse spreadsheet formula injection in a CSV cell.

    A string cell beginning with ``=``, ``+``, ``-``, or ``@`` is interpreted as a formula
    when the CSV is opened in Excel/LibreOffice. Prefix such a value with a single quote so
    it is shown literally. Non-string / non-triggering values pass through unchanged.

    Args:
        value: The cell value about to be written.

    Returns:
        Any: The value, with a leading ``'`` prepended when it would be read as a formula.
    """
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


def _render_csv(payload: Any) -> str:
    """Render ``payload`` as CSV text with a header row (no trailing newline)."""
    rows = _rows_from_payload(payload)
    fields = _ordered_fields(rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: _csv_safe(row.get(field, "")) for field in fields})
    return buffer.getvalue().rstrip("\n")


def _render_table(payload: Any) -> str:
    """Render ``payload`` as a left-aligned, space-padded text table with a header."""
    rows = _rows_from_payload(payload)
    fields = _ordered_fields(rows)
    cells = [
        [("" if row.get(f) is None else str(row.get(f, ""))) for f in fields]
        for row in rows
    ]
    widths = [len(f) for f in fields]
    for cell_row in cells:
        widths = [max(width, len(cell)) for width, cell in zip(widths, cell_row)]
    lines = ["  ".join(field.ljust(widths[i]) for i, field in enumerate(fields))]
    for cell_row in cells:
        lines.append(
            "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cell_row))
        )
    return "\n".join(lines)


def emit(args: argparse.Namespace, payload: Any, *, text: str | None = None) -> None:
    """Print ``payload`` in the format the user asked for (``--format`` / ``--json``).

    The single output sink for a data-emitting verb. ``json`` prints the sanitized compact
    form ``json.dumps(json_sanitize(payload))`` (so a non-finite float becomes ``null``
    rather than invalid ``NaN``); ``csv`` and ``table`` flatten the payload into records;
    ``text`` prints ``text`` when the caller supplied a bespoke human rendering, otherwise it
    falls back to JSON.

    Args:
        args: The parsed arguments (carries ``format`` / ``json``).
        payload: The structured result (dict, list of dicts, or list of scalars).
        text: The human-readable rendering for ``--format text``. When ``None``, ``text``
            mode prints the JSON form (used by verbs whose only output is the payload).

    Examples:
        - JSON is the sanitised compact form:
            ```python
            >>> import argparse
            >>> from pyramids._cli_shared import emit
            >>> emit(argparse.Namespace(output_format="json"), {"a": 1, "b": 2})
            {"a": 1, "b": 2}

            ```
        - CSV flattens a dict to a header + one row:
            ```python
            >>> emit(argparse.Namespace(output_format="csv"), {"a": 1, "b": 2})
            a,b
            1,2

            ```
    """
    fmt = resolved_format(args)
    if fmt == "json":
        print(json.dumps(json_sanitize(payload)))
    elif fmt == "csv":
        print(_render_csv(payload))
    elif fmt == "table":
        print(_render_table(payload))
    elif text is not None:
        print(text)
    else:
        print(json.dumps(json_sanitize(payload)))


class ProgressReporter:
    """A dependency-free progress indicator for the CLI's per-item write loops.

    Writes ``\\r<label>: <done>/<total> (<pct>%)`` to stderr as items complete, and a final
    newline on close. It is a no-op unless the user passed ``--progress`` and output is an
    interactive terminal and ``--quiet`` was not passed — so pipes, logs, and CI stay clean.
    When ``total`` is unknown it reports a running count without a percentage.

    Use it as a context manager around a loop and call :meth:`advance` per item::

        with ProgressReporter(args, len(items), label="items") as progress:
            for item in items:
                ...
                progress.advance()

    Args:
        args: The parsed arguments (carries ``progress`` and ``quiet``).
        total: The number of items, or ``None`` when it is not known up front.
        label: A short noun for the line (e.g. ``"windows"``).
        stream: The stream to draw on; defaults to :data:`sys.stderr` (injectable for tests).
    """

    def __init__(
        self,
        args: argparse.Namespace,
        total: int | None,
        *,
        label: str = "progress",
        stream: TextIO | None = None,
    ) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._total = total
        self._label = label
        self._done = 0
        self.enabled = bool(
            getattr(args, "progress", False)
            and not getattr(args, "quiet", False)
            and getattr(self._stream, "isatty", lambda: False)()
        )

    def advance(self, step: int = 1) -> None:
        """Advance the counter by ``step`` items and redraw the line if enabled.

        Args:
            step: How many items completed since the last call (default ``1``).
        """
        self._done += step
        if not self.enabled:
            return
        if self._total:
            pct = min(100, int(100 * self._done / self._total))
            self._stream.write(f"\r{self._label}: {self._done}/{self._total} ({pct}%)")
        else:
            self._stream.write(f"\r{self._label}: {self._done}")
        self._stream.flush()

    def close(self) -> None:
        """Finish the line with a newline so later output is not glued to the bar."""
        if self.enabled:
            self._stream.write("\n")
            self._stream.flush()

    def __enter__(self) -> ProgressReporter:
        """Enter the context, returning ``self``."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the progress line on exit (success or error)."""
        self.close()


def force_agg_backend() -> None:
    """Force matplotlib's non-interactive Agg backend before any plot import.

    Assigned (not ``setdefault``) so a pre-exported interactive backend such as
    TkAgg cannot win and block on a GUI popup in a headless CLI/CI run. Call it in
    any plotting command before cleopatra/matplotlib is imported.
    """
    os.environ["MPLBACKEND"] = "Agg"


@contextlib.contextmanager
def map_lookup_errors() -> Iterator[None]:
    """Remap a ``KeyError``/``IndexError`` raised in the block to ``ValueError``.

    :func:`pyramids.cli.main` maps only ``ValueError``/``TypeError``/``OSError``/
    ``RuntimeError``/``_PyramidsError`` to the clean one-line ``error:`` exit; a
    ``KeyError`` or ``IndexError`` from a typo'd variable, dimension, label, or
    index would otherwise fall through to the ``unexpected failure`` branch that is
    reserved for genuine internal bugs. Wrap a ``NetCDFBase`` lookup that forwards a
    user token in this manager so such a typo is reported cleanly instead.
    """
    try:
        yield
    except (KeyError, IndexError) as exc:
        message = exc.args[0] if exc.args else str(exc)
        raise ValueError(message) from exc


def json_safe(value: float | None) -> float | None:
    """Map non-finite floats to ``None`` so JSON output stays parseable.

    ``json.dumps`` serialises ``NaN``/``Infinity`` as bare ``NaN`` / ``Infinity``,
    which is not valid JSON and breaks strict consumers (e.g. ``jq``).

    Args:
        value: A float (possibly ``NaN``/infinite) or ``None``.

    Returns:
        float | None: ``value`` unchanged, or ``None`` when it is not finite.

    Examples:
        - A finite float passes through unchanged:
            ```python
            >>> from pyramids._cli_shared import json_safe
            >>> json_safe(3.5)
            3.5

            ```
        - Non-finite floats become ``None`` so ``json.dumps`` stays valid:
            ```python
            >>> json_safe(float("inf")) is None
            True
            >>> json_safe(float("nan")) is None
            True

            ```
        - ``None`` passes straight through:
            ```python
            >>> json_safe(None) is None
            True

            ```
    """
    result: float | None = value
    if isinstance(value, float) and not math.isfinite(value):
        result = None
    return result


def refuse_existing(path: str, overwrite: bool) -> None:
    """Raise if ``path`` exists and ``--overwrite`` was not passed.

    Args:
        path: Destination path the command is about to write.
        overwrite: Whether the user passed ``--overwrite``.

    Raises:
        ValueError: ``path`` already exists and ``overwrite`` is ``False``.

    Examples:
        - A path that does not exist is allowed (returns ``None``):
            ```python
            >>> from pyramids._cli_shared import refuse_existing
            >>> refuse_existing("no_such_file_8f3a1c.tif", overwrite=False) is None
            True

            ```
        - ``overwrite=True`` never refuses, even for a path that exists:
            ```python
            >>> import os, tempfile
            >>> handle = tempfile.NamedTemporaryFile(delete=False)
            >>> _ = handle.close()
            >>> refuse_existing(handle.name, overwrite=True) is None
            True
            >>> os.unlink(handle.name)

            ```
    """
    if not overwrite and os.path.exists(path):
        raise ValueError(
            f"output {path!r} already exists; pass --overwrite to replace it."
        )


def refuse_non_empty_dir(directory: str, overwrite: bool) -> None:
    """Refuse a non-empty output directory unless `--overwrite` was passed.

    The verbs that emit many files into one directory (the `collection` per-timestep
    writers and `process run`) use this where a single-file verb uses
    :func:`refuse_existing`. A missing or empty directory is always allowed; one with
    contents is refused so a stale run is not silently mixed with a new one.

    Args:
        directory: The output directory the command is about to populate.
        overwrite: Whether the user passed `--overwrite`.

    Raises:
        ValueError: `directory` exists, is non-empty, and `overwrite` is
            `False`.

    Examples:
        - An empty directory is allowed; once it holds a file it is refused, unless
          `overwrite=True`:
            ```python
            >>> import os, tempfile
            >>> from pyramids._cli_shared import refuse_non_empty_dir
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     refuse_non_empty_dir(directory, overwrite=False)
            ...     open(os.path.join(directory, "old.tif"), "w").close()
            ...     refuse_non_empty_dir(directory, overwrite=True)
            ...     try:
            ...         refuse_non_empty_dir(directory, overwrite=False)
            ...     except ValueError as error:
            ...         print("is not empty" in str(error))
            True

            ```
    """
    if not overwrite and os.path.isdir(directory) and os.listdir(directory):
        raise ValueError(
            f"output directory {directory!r} is not empty; pass --overwrite to "
            "write into it anyway."
        )


def info_print(args: argparse.Namespace, message: str) -> None:
    """Print an informational line unless the global ``--quiet`` flag was passed.

    Errors always print (handlers raise, and :func:`pyramids.cli.main` reports
    them on stderr); this only gates the success chatter (``wrote …`` etc.).

    Args:
        args: The parsed arguments (carries the top-level ``quiet`` flag).
        message: The line to print to stdout.
    """
    if not getattr(args, "quiet", False):
        print(message)


def warn_renamed_command(command_path: str, old: str, new: str, ref: str) -> None:
    """Tell a CLI user on stderr that a subcommand was renamed, and to what.

    A :class:`DeprecationWarning` is the wrong channel for an end user: Python hides it by
    default, so a script calling the old spelling would keep working silently until the
    alias is removed. stderr is the visible channel, and it does not pollute stdout that a
    caller may be parsing.

    Args:
        command_path: The command group prefix the user types, e.g. ``"pyramids raster"``.
        old: The deprecated subcommand the user typed, e.g. ``"warp"``.
        new: What to use instead, as they would type it, e.g. ``"reproject"``.
        ref: The issue/PR reference to cite, e.g. ``"#1883"``.
    """
    print(
        f"warning: `{command_path} {old}` is deprecated and will be removed in a future "
        f"release; use `{command_path} {new}` ({ref}).",
        file=sys.stderr,
    )


# Output-extension -> OGR driver (alias or literal GDAL name, both accepted by
# FeatureCollection.to_file via its Catalog). FeatureCollection.to_file defaults
# to GeoJSON regardless of extension, so the CLI resolves the driver itself.
# Shared by the vector, fetch (OGC), and mesh groups.
VECTOR_DRIVER_BY_EXT = {
    ".geojson": "geojson",
    ".json": "geojson",
    ".shp": "ESRI Shapefile",
    ".gpkg": "gpkg",
    ".fgb": "FlatGeobuf",
    ".gml": "GML",
    ".kml": "KML",
}


def resolve_vector_driver(path: str, explicit: str | None) -> str:
    """Return the OGR driver for ``path``: ``explicit`` if given, else by extension.

    Args:
        path: The destination vector path.
        explicit: The value of ``--driver`` (``None`` if not passed).

    Returns:
        str: A driver alias or literal GDAL name for ``FeatureCollection.to_file``.

    Raises:
        ValueError: No ``--driver`` and the extension is not a known vector one.

    Examples:
        - An explicit driver wins and is returned unchanged:
            ```python
            >>> from pyramids._cli_shared import resolve_vector_driver
            >>> resolve_vector_driver("out.weird", "GPKG")
            'GPKG'

            ```
        - A known extension maps to its OGR driver:
            ```python
            >>> resolve_vector_driver("roads.gpkg", None)
            'gpkg'
            >>> resolve_vector_driver("pts.shp", None)
            'ESRI Shapefile'

            ```
        - An unknown extension with no explicit driver is refused:
            ```python
            >>> resolve_vector_driver("out.weird", None)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: cannot infer a vector driver from 'out.weird'; pass --driver ...

            ```
    """
    if explicit:
        return explicit
    ext = os.path.splitext(path)[1].lower()
    driver = VECTOR_DRIVER_BY_EXT.get(ext)
    if driver is None:
        raise ValueError(
            f"cannot infer a vector driver from {path!r}; pass --driver "
            f"(known extensions: {sorted(VECTOR_DRIVER_BY_EXT)})"
        )
    return driver
