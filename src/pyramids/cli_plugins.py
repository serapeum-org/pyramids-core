"""Plugin discovery for the ``pyramids`` CLI (E-4 / #1492).

A third-party package can contribute its own ``pyramids`` subcommands by advertising an
entry point in the :data:`PLUGIN_GROUP` group whose value is an
``add_<domain>_commands(sub)`` callable — the same registration shape the built-in groups
use. At startup the CLI discovers those entry points and calls each one with the top-level
subparsers action, so an installed plugin's verbs appear under ``pyramids`` automatically.

A plugin's ``pyproject.toml`` registers one like::

    [project.entry-points."pyramids.cli_commands"]
    citymodels = "pyramids_citymodels.cli:add_citymodels_commands"

Discovery is failure-isolated: a plugin that fails to import or raises while registering is
recorded and skipped, never crashing the whole CLI. ``pyramids plugins list`` reports what
is installed and whether each plugin loaded. Everything here is standard-library
(:mod:`importlib.metadata`), so it adds no dependency.

Startup trade-off: plugin registration callables are imported and run on **every** invocation
(including ``--help``/``--version``), because the full command tree must be known before
argparse parses. This is the standard entry-point-plugin cost; lazy loading (only when the
dispatched group is unknown to the built-ins) is a possible future optimization if startup
latency ever matters, but it is deliberately out of scope here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any

from pyramids._cli_shared import (
    HELP_JSON,
    emit,
    mark_format_support,
)
from pyramids.base._driver_discovery import PLUGIN_CONTRACTS
from pyramids.base.gdal_plugin_conformance import assert_gdal_plugin_path_conforms

PLUGIN_GROUP = PLUGIN_CONTRACTS["cli_commands"].group

# Registration failures captured by the last `load_plugin_commands` call, keyed by plugin
# name. `discover_plugins` only *imports* each plugin (so `plugins list` can report import
# status) and never runs the registration callable, so a plugin that imports cleanly but
# raises while registering its verbs would otherwise look healthy to `plugins list`. The
# parser is always built (running `load_plugin_commands`) before any verb is dispatched, so
# this stash is populated by the time `_cmd_plugins_list` reads it (#1963).
_REGISTRATION_ERRORS: dict[str, str] = {}


@dataclass
class PluginRecord:
    """One discovered plugin entry point and the outcome of loading it.

    Attributes:
        name: The entry-point name (the plugin's short id).
        value: Its target string, `module:attr` for every seam but the GDAL plugin path.
        distribution: The installed distribution that provides it, or `"?"` if unknown.
        version: The distribution version, or `"?"` if unknown.
        error: `None` if the target could be imported (for a GDAL plugin path, if it names a
            directory that exists), else the error message.
        group: The entry-point group it is registered under; the CLI-command group by default.

    Examples:
        - A record for a plugin that loaded cleanly reports no error:
            ```python
            >>> from pyramids.cli_plugins import PluginRecord
            >>> record = PluginRecord("citymodels", "pkg.cli:add", "pyramids-citymodels", "1.0", None)
            >>> record.name
            'citymodels'
            >>> record.error is None
            True

            ```
        - A record for a broken plugin carries the failure message:
            ```python
            >>> record = PluginRecord("ghost", "ghost:add", "?", "?", "ImportError: no module named 'ghost'")
            >>> record.version
            '?'
            >>> "ImportError" in record.error
            True

            ```
    """

    name: str
    value: str
    distribution: str
    version: str
    error: str | None
    group: str = PLUGIN_GROUP


def _entry_points() -> list[Any]:
    """Return the entry points registered under :data:`PLUGIN_GROUP` (possibly empty)."""
    return list(entry_points(group=PLUGIN_GROUP))


def _installed_plugins() -> list[Any]:
    """Return the entry points registered under any pyramids plugin seam (possibly empty)."""
    return [
        ep
        for contract in PLUGIN_CONTRACTS.values()
        for ep in entry_points(group=contract.group)
        if getattr(ep, "group", PLUGIN_GROUP) == contract.group
    ]


def _load_for_status(ep: Any) -> None:
    """Import one entry point's target, raising when that fails.

    The rules of its seam are not checked, so a plugin that its seam rejects, for example for its
    `api_version`, passes here. The value of a `gdal_plugin_path` entry point names a directory, so
    that one is resolved to the directory instead.

    Args:
        ep: The entry point to import.

    Raises:
        Exception: Whatever the import raised, or an `AssertionError` when a `gdal_plugin_path`
            value does not resolve to a directory.
    """
    if getattr(ep, "group", PLUGIN_GROUP) == PLUGIN_CONTRACTS["gdal_plugin_path"].group:
        assert_gdal_plugin_path_conforms(ep.value)
    else:
        ep.load()


def discover_plugins(eps: list[Any] | None = None) -> list[PluginRecord]:
    """Discover plugin entry points and whether each one can be imported.

    A record without an error means only that: its seam can still reject the plugin when pyramids
    uses it. No commands are registered here either; `load_plugin_commands` does that.

    Args:
        eps: Entry points to inspect; defaults to the installed ones of every plugin seam
            (injectable for testing).

    Returns:
        list[PluginRecord]: One record per entry point, sorted by group and then name.
    """
    records: list[PluginRecord] = []
    for ep in _installed_plugins() if eps is None else eps:
        dist = getattr(ep, "dist", None)
        error: str | None = None
        try:
            _load_for_status(ep)
        except Exception as exc:  # noqa: BLE001 - a broken plugin must not break discovery
            error = f"{type(exc).__name__}: {exc}"
        records.append(
            PluginRecord(
                name=getattr(ep, "name", "?"),
                value=getattr(ep, "value", "?"),
                distribution=getattr(dist, "name", "?") if dist is not None else "?",
                version=getattr(dist, "version", "?") if dist is not None else "?",
                error=error,
                group=getattr(ep, "group", PLUGIN_GROUP),
            )
        )
    return sorted(records, key=lambda record: (record.group, record.name))


def load_plugin_commands(
    sub: argparse._SubParsersAction, eps: list[Any] | None = None
) -> list[str]:
    """Register every installed plugin's commands onto the subparsers, skipping broken ones.

    Args:
        sub: The top-level ``add_subparsers`` action to register plugin verbs onto.
        eps: Entry points to load; defaults to the installed ones (injectable for testing).

    Side effect:
        Records each failure in :data:`_REGISTRATION_ERRORS` (keyed by plugin name, cleared
        first) so ``pyramids plugins list`` can report a registration failure it could not
        otherwise observe — see :func:`discover_plugins`.

    Returns:
        list[str]: Error messages for plugins that failed to load/register (empty if all OK).
    """
    errors: list[str] = []
    _REGISTRATION_ERRORS.clear()
    for ep in _entry_points() if eps is None else eps:
        name = getattr(ep, "name", "?")
        try:
            register = ep.load()
            register(sub)
        except Exception as exc:  # noqa: BLE001 - one bad plugin must not break the CLI
            detail = f"{type(exc).__name__}: {exc}"
            _REGISTRATION_ERRORS[name] = detail
            errors.append(f"{name}: {detail}")
    return errors


def _cmd_plugins_list(args: argparse.Namespace) -> int:
    """Handle `pyramids plugins list` — report every installed plugin and its status.

    `ok` means that the plugin could be imported and, for a CLI plugin, that it registered its
    commands. It does not mean that its seam accepts it: a driver with the wrong `api_version` is
    listed as `ok` too.

    Args:
        args: Parsed args (carries the global `format` / `json` for output).

    Returns:
        int: `0` on success (an empty list when no plugins are installed).
    """
    records = discover_plugins()
    # `discover_plugins` sees import failures; a registration failure is only visible in the
    # stash `load_plugin_commands` filled when the parser was built (#1963). Fold it in so a
    # plugin that imported cleanly but raised while registering is reported, not shown as ok.
    resolved = [
        (
            record,
            record.error
            or (
                _REGISTRATION_ERRORS.get(record.name)
                if record.group == PLUGIN_GROUP
                else None
            ),
        )
        for record in records
    ]
    payload = [
        {
            "name": record.name,
            "group": record.group,
            "distribution": record.distribution,
            "version": record.version,
            "status": "ok" if error is None else "error",
            "target": record.value,
            "error": error,
        }
        for record, error in resolved
    ]
    if not records:
        text = "no pyramids CLI plugins, drivers or backends installed"
    else:
        text = "\n".join(
            f"{record.group}  {record.name}  {record.version}  "
            f"{'ok' if error is None else 'ERROR: ' + error}"
            for record, error in resolved
        )
    emit(args, payload, text=text)
    return 0


def add_plugins_commands(sub: argparse._SubParsersAction) -> None:
    """Register the ``plugins`` command group on the top-level subparsers.

    Args:
        sub: The top-level ``add_subparsers`` action to register onto.
    """
    plugins = sub.add_parser("plugins", help="inspect installed pyramids plugins")
    plugins_sub = plugins.add_subparsers(dest="plugins_command", required=True)
    listing = plugins_sub.add_parser(
        "list", help="list installed pyramids plugins and their load status"
    )
    listing.add_argument("--json", action="store_true", help=HELP_JSON)
    listing.set_defaults(func=_cmd_plugins_list)
    mark_format_support(listing)
