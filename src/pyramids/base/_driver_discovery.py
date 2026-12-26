"""Shared contract-validation and token helpers for pyramids' driver-discovery hooks.

pyramids exposes parallel entry-point driver hooks that share the same contract *shape*: a driver is
a class whose claims (``name`` / ``long_name`` / ``suffixes`` / ``schemes`` / ``capabilities`` /
``api_version`` / ``extra``) are read without constructing it, validated against the contract, and
cached. This module holds the parts that are identical across hooks — the optional-dependency probe,
the suffix/scheme token shapes, the source/declared token extraction, and the whole validation
decision — so each hook configures the few things that differ (its API version, reserved names,
capability tokens, which capabilities promise a method, and whether it validates a ``preempts``
attribute) instead of copying the logic.

All four driver hooks -- **raster** (:mod:`pyramids.dataset._drivers`), **vector**
(:mod:`pyramids.feature._drivers`), **sampling** (:mod:`pyramids.feature._sampling_drivers`) and
**mesh** (:mod:`pyramids.netcdf.ugrid._drivers`) -- call it. Besides the validation decision, it
also owns the two discovery steps that were copied across those hooks: :func:`load_driver` (load one
entry point, skip-and-warn on any failure, optionally construct) and :func:`fill_registry` (walk a
hook's discovered entry points, first-name-wins, warn on a collision). Each hook keeps only its own
cache, its re-entrancy marker and its thin routing helpers.

Nothing here imports the rest of pyramids, so it is safe to import from any hook without a cycle.
Validation normally reports a problem as a message string rather than raising, and the token helpers
answer with a set — but a pathological driver attribute can still raise: an unhashable capability
token trips ``set(...)`` with a ``TypeError``, and a ``__str__`` that raises trips ``str(source)`` in
:func:`extract_tokens`. Each hook's per-driver loader wraps the call in ``try/except`` so such a
driver is skipped with a warning rather than crashing discovery.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint
from importlib.util import find_spec
from typing import Any

__all__ = [
    "assert_driver_conforms",
    "check_driver",
    "declared_route_tokens",
    "extra_missing",
    "extract_tokens",
    "fill_registry",
    "is_scheme_token",
    "is_suffix_token",
    "load_driver",
    "lower_string_tokens",
    "validate_driver",
    "EntryPointRegistry",
    "PluginContract",
    "PLUGIN_CONTRACTS",
]


@dataclass(frozen=True)
class PluginContract:
    """The contract one pyramids plugin seam publishes, recorded as data.

    One descriptor per entry-point group. The four driver hooks run from theirs through
    `EntryPointRegistry`, so their constants, validation and discovery cannot disagree with it. The
    backend, renderer, path and command seams keep their own loaders, whose policies differ on
    purpose; their descriptors record those policies and never normalise them, because making them
    uniform would break `pyramids-lazy` and `pyramids-cuda`.

    Attributes:
        group: The published entry-point group. External contract: it never changes spelling.
        label: How the seam names itself in a warning, e.g. `Raster`.
        kind: `driver`, `backend`, `renderer`, `module_path` or `command`.
        object_kind: What discovery keeps: a `class`, an `instance`, a `callable`, or a
            `module_path` that is resolved without being imported.
        api_version: The contract version core speaks, or `None` where the seam has none.
        version_policy: `exact` (a plugin declares exactly it), `at_least`, or `none`.
        absence_policy: What core does when no plugin is installed: `builtin` (the built-in reader
            carries on), `raise`, `return_none` (silently, for the CPU path) or `ignore`.
        capability_policy: How optional abilities are found: `declared` (a validated `capabilities`
            set), `method_presence` (looked up by name when needed) or `none`.
        failure_policy: What core does with a plugin that is installed but unusable: `warn_skip`,
            `record` (reported by `pyramids plugins list`) or `skip` (without a warning).
        unknown_name_error: The exception raised for a name nothing is registered under, or `None`
            where a plugin is never requested by name.
        conformance_kit: Dotted path of the `assert_*_conforms` function plugin authors run.
        registry_discovery: `False` only for `gdal_plugin_path`, which resolves module names while
            pyramids is being imported, before GDAL registers its drivers.
        capabilities: Every capability token a driver may declare.
        reserved_names: Lowercased names a plugin may not claim.
        reserved_blurb: What the reserved names identify, for the message.
        base_methods: Methods a driver must have whatever it declares.
        method_capabilities: Maps a capability token to the method it promises.
        required_capability: The one token every driver must declare, or `None`.
        exclusive_capabilities: Tokens of which a driver must declare exactly one, or `None`.
        require_schemes: Whether a driver must carry a `schemes` attribute.
        validate_preempts: Whether an optional `preempts` attribute is checked.
    """

    group: str
    label: str
    kind: str
    object_kind: str
    api_version: int | None
    version_policy: str
    capability_policy: str
    absence_policy: str
    failure_policy: str
    unknown_name_error: str | None
    conformance_kit: str
    registry_discovery: bool = True
    capabilities: frozenset[str] = frozenset()
    reserved_names: frozenset[str] = frozenset()
    reserved_blurb: str = ""
    base_methods: tuple[str, ...] = ()
    method_capabilities: Mapping[str, str] = field(default_factory=dict)
    required_capability: str | None = None
    exclusive_capabilities: frozenset[str] | None = None
    require_schemes: bool = True
    validate_preempts: bool = False

    @property
    def required_api_version(self) -> int:
        """The contract version, for a seam that has one.

        Raises:
            ValueError: The seam publishes no contract version.
        """
        if self.api_version is None:
            raise ValueError(f"{self.group} publishes no api_version")
        return self.api_version


PLUGIN_CONTRACTS: dict[str, PluginContract] = {
    "raster_drivers": PluginContract(
        group="pyramids.raster_drivers",
        label="Raster",
        kind="driver",
        object_kind="class",
        api_version=1,
        version_policy="exact",
        capability_policy="declared",
        absence_policy="builtin",
        failure_policy="warn_skip",
        unknown_name_error="DriverNotExistError",
        conformance_kit="pyramids.dataset.driver_conformance.assert_raster_driver_conforms",
        capabilities=frozenset({"read", "read_collection", "needs_auth"}),
        reserved_names=frozenset({"gdal"}),
        reserved_blurb="GDAL reader",
        base_methods=("can_open", "read"),
        method_capabilities={"read_collection": "read_collection"},
        required_capability="read",
        validate_preempts=True,
    ),
    "vector_drivers": PluginContract(
        group="pyramids.vector_drivers",
        label="Vector",
        kind="driver",
        object_kind="class",
        api_version=1,
        version_policy="exact",
        capability_policy="declared",
        absence_policy="builtin",
        failure_policy="warn_skip",
        unknown_name_error="DriverNotExistError",
        conformance_kit="pyramids.feature.driver_conformance.assert_vector_driver_conforms",
        capabilities=frozenset({"read", "needs_auth"}),
        reserved_names=frozenset({"ogr"}),
        reserved_blurb="OGR reader",
        base_methods=("can_open", "read"),
        required_capability="read",
    ),
    "sampling_drivers": PluginContract(
        group="pyramids.sampling_drivers",
        label="Sampling",
        kind="driver",
        object_kind="class",
        api_version=1,
        version_policy="exact",
        capability_policy="declared",
        absence_policy="raise",
        failure_policy="warn_skip",
        unknown_name_error="DriverNotExistError",
        conformance_kit=(
            "pyramids.feature.sampling_driver_conformance.assert_sampling_driver_conforms"
        ),
        capabilities=frozenset({"read", "needs_auth"}),
        reserved_blurb="built-in sampling reader",
        base_methods=("can_open", "read"),
        required_capability="read",
    ),
    "mesh_drivers": PluginContract(
        group="pyramids.mesh_drivers",
        label="Mesh",
        kind="driver",
        object_kind="instance",
        api_version=1,
        version_policy="exact",
        capability_policy="declared",
        absence_policy="builtin",
        failure_policy="warn_skip",
        unknown_name_error="UnsupportedMeshFormatError",
        conformance_kit=(
            "pyramids.netcdf.ugrid.mesh_driver_conformance.assert_mesh_driver_conforms"
        ),
        capabilities=frozenset(
            {
                "read_mesh",
                "read_data",
                "needs_mesh",
                "write_mesh",
                "write_data",
                "lazy_data",
                "multi_mesh",
            }
        ),
        reserved_names=frozenset({"ugrid", "netcdf"}),
        reserved_blurb="reader",
        base_methods=("can_open", "mesh_names"),
        method_capabilities={
            "read_mesh": "read",
            "needs_mesh": "read_data",
            "write_mesh": "write",
        },
        exclusive_capabilities=frozenset({"read_mesh", "needs_mesh"}),
        require_schemes=False,
    ),
    "compute_backend": PluginContract(
        group="pyramids.compute_backend",
        label="Compute backend",
        kind="backend",
        object_kind="instance",
        api_version=2,
        version_policy="at_least",
        capability_policy="method_presence",
        absence_policy="raise",
        failure_policy="warn_skip",
        unknown_name_error=None,
        conformance_kit="pyramids.base.backend_conformance.assert_compute_backend_conforms",
    ),
    "plot_backends": PluginContract(
        group="pyramids.plot_backends",
        label="Plot backend",
        kind="renderer",
        object_kind="callable",
        api_version=None,
        version_policy="none",
        capability_policy="none",
        absence_policy="raise",
        failure_policy="warn_skip",
        unknown_name_error="OptionalPackageDoesNotExist",
        conformance_kit="pyramids.base.plot_backend_conformance.assert_plot_backend_conforms",
    ),
    "gpu_backend": PluginContract(
        group="pyramids.gpu_backend",
        label="GPU backend",
        kind="backend",
        object_kind="instance",
        api_version=1,
        version_policy="at_least",
        capability_policy="method_presence",
        absence_policy="return_none",
        failure_policy="warn_skip",
        unknown_name_error=None,
        conformance_kit="pyramids.base.backend_conformance.assert_gpu_backend_conforms",
    ),
    "gdal_plugin_path": PluginContract(
        group="pyramids.gdal_plugin_path",
        label="GDAL plugin path",
        kind="module_path",
        object_kind="module_path",
        api_version=None,
        version_policy="none",
        capability_policy="none",
        absence_policy="ignore",
        failure_policy="skip",
        unknown_name_error=None,
        conformance_kit="pyramids.base.gdal_plugin_conformance.assert_gdal_plugin_path_conforms",
        registry_discovery=False,
    ),
    "cli_commands": PluginContract(
        group="pyramids.cli_commands",
        label="CLI command",
        kind="command",
        object_kind="callable",
        api_version=None,
        version_policy="none",
        capability_policy="none",
        absence_policy="ignore",
        failure_policy="record",
        unknown_name_error=None,
        conformance_kit="pyramids.cli_plugin_conformance.assert_cli_plugin_conforms",
    ),
}
"""Every pyramids plugin seam, keyed by a short name."""


class EntryPointRegistry:
    """Validation and discovery for one driver hook, parameterised by its `PluginContract`.

    Holds what the four driver hooks used to repeat: the contract check, the thread-local marker
    that lets a plugin re-enter discovery from its own import, and the lock that publishes a result.
    The hook keeps its cache and its own `entry_points` reference, which are the two places a test
    or a doctest injects drivers.

    Args:
        contract: The seam's descriptor. It must be a `driver` seam.

    Raises:
        ValueError: The contract is not a driver seam, so it has no driver contract to enforce.
    """

    def __init__(self, contract: PluginContract) -> None:
        if contract.kind != "driver":
            raise ValueError(
                f"{contract.group} is a {contract.kind} seam; EntryPointRegistry serves drivers"
            )
        self.contract = contract
        self.in_progress = threading.local()
        self.publish_lock = threading.Lock()

    def validate(self, driver: Any) -> str | None:
        """Check a driver against the contract.

        Args:
            driver: The driver class, or the constructed driver for a hook that keeps instances.

        Returns:
            A message naming the first problem, or `None` when the driver is usable.
        """
        contract = self.contract
        return validate_driver(
            driver,
            api_version=contract.required_api_version,
            reserved_names=contract.reserved_names,
            reserved_blurb=contract.reserved_blurb,
            capabilities=contract.capabilities,
            method_capabilities=contract.method_capabilities,
            validate_preempts=contract.validate_preempts,
            require_schemes=contract.require_schemes,
            required_capability=contract.required_capability,
            exclusive_capabilities=contract.exclusive_capabilities,
            base_methods=contract.base_methods,
        )

    def discover(self, discovered: Iterable[EntryPoint]) -> dict[str, Any]:
        """Load the hook's entry points into drivers, keyed by name, in discovery order.

        Runs with no lock held, because it imports third-party code. While it runs, a plugin that
        re-enters the hook on this thread sees the partly built mapping instead of recursing.

        Args:
            discovered: The hook's own `entry_points(group=...)` result.

        Returns:
            The usable drivers. A name collision keeps the first and warns.
        """
        resolved: dict[str, Any] = {}
        self.in_progress.resolved = resolved
        try:
            fill_registry(
                resolved,
                discovered,
                kind=self.contract.label,
                validate=self.validate,
                construct=self.contract.object_kind == "instance",
            )
        finally:
            self.in_progress.resolved = None
        return resolved


def extra_missing(extra: Any) -> bool:
    """Return whether a driver's declared ``extra`` dependency is not importable.

    Uses :func:`importlib.util.find_spec`, which locates a module without importing it, so probing
    for an optional backend never imports it. A probe that itself raises (a missing parent package)
    counts as missing.

    Args:
        extra: The driver's ``extra`` attribute — an import name, or ``None``.

    Returns:
        True when ``extra`` names a package that cannot be found.

    Examples:
        - A present stdlib module is not missing; a bogus name is:
            ```python
            >>> from pyramids.base._driver_discovery import extra_missing
            >>> extra_missing("os")
            False
            >>> extra_missing("no_such_backend_xyz")
            True
            >>> extra_missing(None)
            False

            ```
    """
    if not extra or not isinstance(extra, str):
        return False
    try:
        return find_spec(extra) is None
    except (ImportError, ValueError):
        return True


def is_suffix_token(token: Any) -> bool:
    """Whether ``token`` is a valid lowercase, dot-prefixed suffix, e.g. ``".nat"``.

    Args:
        token: A candidate suffix.

    Returns:
        True when ``token`` is a lowercase string of length >= 2 starting with a dot.
    """
    return (
        isinstance(token, str)
        and token.startswith(".")
        and len(token) >= 2
        and token == token.lower()
    )


def is_scheme_token(token: Any) -> bool:
    """Whether ``token`` is a valid lowercase URL scheme without ``://``, e.g. ``"ee"``.

    Args:
        token: A candidate scheme.

    Returns:
        True when ``token`` is a non-empty lowercase string with no whitespace, no leading dot, and
        no ``://``.
    """
    return (
        isinstance(token, str)
        and bool(token)
        and not any(character.isspace() for character in token)
        and token == token.lower()
        and not token.startswith(".")
        and "://" not in token
    )


def lower_string_tokens(value: Any) -> set[str]:
    """The lowercased string members of a suffix/scheme/preempts container; empty if malformed.

    Never raises. Only a ``tuple`` / ``list`` / ``set`` / ``frozenset`` is iterated — a missing
    attribute passed as its ``getattr`` default, a bare string (which would otherwise unpack into
    single characters), a non-iterable, or an object whose ``__iter__`` raises all yield an empty
    set rather than being iterated. Non-string members are filtered out.

    Args:
        value: A driver's ``suffixes`` / ``schemes`` / ``preempts`` attribute value.

    Returns:
        set[str]: The lowercased string tokens, possibly empty.

    Examples:
        - A well-formed container is lowercased; a malformed one is empty:
            ```python
            >>> from pyramids.base._driver_discovery import lower_string_tokens
            >>> sorted(lower_string_tokens((".NAT", ".tif")))
            ['.nat', '.tif']
            >>> lower_string_tokens(".nat")
            set()
            >>> lower_string_tokens(True)
            set()

            ```
    """
    if not isinstance(value, (tuple, list, set, frozenset)):
        return set()
    return {token.lower() for token in value if isinstance(token, str)}


def extract_tokens(source: Any) -> set[str]:
    """The URL scheme and file suffix of ``source``, lowercased, for a suffix/scheme match.

    Keys off the **final path component's last suffix** and the **leading URL scheme** only — not a
    VSI chain's inner scheme, not a compound suffix (``foo.tar.gz`` → ``.gz``). A ``?query`` or
    ``#fragment`` is stripped first, a trailing slash on a directory source is ignored, and a
    leading-dot-only name (a dotfile like ``.bashrc``) has no suffix.

    Args:
        source: The source a caller passed to a hook's ``read_file``.

    Returns:
        The non-empty members of ``{scheme, suffix}`` — ``scheme`` without ``://`` (e.g. ``"s3"``)
        and ``suffix`` dot-prefixed (e.g. ``".tif"``), matching the ``suffixes`` / ``schemes``
        spellings.

    Examples:
        - A URL contributes both its scheme and its suffix; a bare id neither:
            ```python
            >>> from pyramids.base._driver_discovery import extract_tokens
            >>> sorted(extract_tokens("s3://bucket/key.tif"))
            ['.tif', 's3']
            >>> extract_tokens("/data/S2_X.SAFE/") == {".safe"}
            True
            >>> extract_tokens("MODIS-asset-id")
            set()

            ```
    """
    text = str(source)
    scheme = text.split("://", 1)[0].lower() if "://" in text else ""
    path_part = text.split("://", 1)[-1].split("?", 1)[0].split("#", 1)[0]
    name = path_part.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    head, dot, ext = name.rpartition(".")
    suffix = f".{ext.lower()}" if dot and head and ext else ""
    return {token for token in (scheme, suffix) if token}


def validate_driver(
    driver: Any,
    *,
    api_version: int,
    reserved_names: frozenset[str],
    reserved_blurb: str,
    capabilities: frozenset[str],
    method_capabilities: Mapping[str, str] | None = None,
    validate_preempts: bool = False,
    require_schemes: bool = True,
    required_capability: str | None = "read",
    exclusive_capabilities: frozenset[str] | None = None,
    base_methods: tuple[str, ...] = ("can_open", "read"),
) -> str | None:
    """Check a driver against a hook's contract, returning the first problem or ``None``.

    Shared by every driver hook; the hook supplies the parts that differ between raster, vector,
    sampling and mesh via the keyword arguments below, so what is "always required" is per hook, not
    universal.
    The checks run in a fixed order so the message a caller warns with always names the first thing
    wrong.

    Args:
        driver: The driver to check. The raster, vector and sampling hooks pass the loaded class
            (never constructed); the mesh hook caches instances and passes a constructed driver.
            Only attributes and methods are read, so either works.
        api_version: The contract version this hook speaks; a driver must declare exactly it.
        reserved_names: Lowercased names a plugin may not claim (they name the built-in reader).
        reserved_blurb: What the reserved names identify, for the message (e.g. ``"GDAL reader"``).
        capabilities: Every capability token this hook accepts. Which token(s) a driver must
            declare is set by ``required_capability`` / ``exclusive_capabilities`` below, not fixed
            to ``"read"``.
        method_capabilities: Maps a capability token to the method it promises, required only when
            the token is declared (e.g. ``{"read_collection": "read_collection"}``). The methods
            required regardless of capabilities are ``base_methods`` below, not fixed to
            ``can_open`` / ``read``.
        validate_preempts: When True, also validate an optional ``preempts`` attribute's shape and
            tokens (the raster hook); vector/sampling/mesh leave it False.
        require_schemes: When True (raster/vector/sampling) a ``schemes`` attribute is required and
            routes alongside ``suffixes``; when False (mesh) there are no schemes and ``suffixes``
            alone must be non-empty.
        required_capability: A single capability token every driver must declare (``"read"`` for
            raster/vector/sampling); ``None`` when the requirement is expressed by
            ``exclusive_capabilities`` instead (mesh).
        exclusive_capabilities: When given, the driver must declare exactly one of these tokens
            (mesh's ``read_mesh`` / ``needs_mesh``); ``None`` to skip this rule.
        base_methods: The methods required regardless of capabilities (``("can_open", "read")`` for
            raster/vector/sampling, ``("can_open", "mesh_names")`` for mesh).

    Returns:
        A message naming the first problem found, or ``None`` when the driver is usable.
    """
    return _validate(
        driver,
        api_version=api_version,
        reserved_names=reserved_names,
        reserved_blurb=reserved_blurb,
        capabilities=capabilities,
        method_capabilities=method_capabilities or {},
        validate_preempts=validate_preempts,
        require_schemes=require_schemes,
        required_capability=required_capability,
        exclusive_capabilities=exclusive_capabilities,
        base_methods=base_methods,
    )


def _validate(
    driver: Any,
    *,
    api_version: int,
    reserved_names: frozenset[str],
    reserved_blurb: str,
    capabilities: frozenset[str],
    method_capabilities: Mapping[str, str],
    validate_preempts: bool,
    require_schemes: bool = True,
    required_capability: str | None = "read",
    exclusive_capabilities: frozenset[str] | None = None,
    base_methods: tuple[str, ...] = ("can_open", "read"),
) -> str | None:
    """Check the class-level claims, then defer to :func:`_validate_tokens`.

    Args:
        driver: The loaded driver class to check.
        api_version: The contract version the hook speaks.
        reserved_names: Lowercased names a plugin may not claim.
        reserved_blurb: What the reserved names identify, for the message.
        capabilities: Every capability token the hook accepts.
        method_capabilities: Capability-token → promised-method mapping.
        validate_preempts: Whether to validate a ``preempts`` attribute.
        require_schemes: Whether a ``schemes`` attribute is required and routes (False for mesh).
        required_capability: A single token every driver must declare, or ``None`` when the
            requirement is expressed by ``exclusive_capabilities`` instead.
        exclusive_capabilities: When given, exactly one of these tokens must be declared; ``None``
            to skip this rule.
        base_methods: The methods required regardless of capabilities.

    Returns:
        The first problem message, or ``None``.
    """
    problem: str | None = None
    required = [
        "name",
        "long_name",
        "api_version",
        "suffixes",
        *(["schemes"] if require_schemes else []),
        "capabilities",
    ]
    missing = [attribute for attribute in required if not hasattr(driver, attribute)]
    name = getattr(driver, "name", None)
    raw_capabilities = getattr(driver, "capabilities", None)

    if missing:
        problem = f"missing attribute(s) {missing}"
    elif not isinstance(name, str) or not name.strip():
        problem = f"declares name {name!r}; a driver needs a non-blank string name"
    elif name.strip().lower() in reserved_names:
        problem = (
            f"declares the reserved name {name!r}; {sorted(reserved_names)} identify pyramids' "
            f"built-in {reserved_blurb} in listings and in `driver=`"
        )
    elif not isinstance(getattr(driver, "long_name", None), str):
        problem = "declares a non-string long_name"
    elif getattr(driver, "api_version", None) != api_version:
        problem = (
            f"declares api_version {getattr(driver, 'api_version', None)!r}, but this pyramids "
            f"speaks version {api_version}"
        )
    elif not isinstance(raw_capabilities, (set, frozenset, tuple, list)):
        problem = (
            f"declares capabilities {raw_capabilities!r}; expected a set of tokens from "
            f"{sorted(capabilities)}"
        )
    else:
        problem = _validate_tokens(
            driver,
            set(raw_capabilities),
            capabilities=capabilities,
            method_capabilities=method_capabilities,
            validate_preempts=validate_preempts,
            require_schemes=require_schemes,
            required_capability=required_capability,
            exclusive_capabilities=exclusive_capabilities,
            base_methods=base_methods,
        )
    return problem


def _capability_requirement_problem(
    declared: set,
    *,
    required_capability: str | None,
    exclusive_capabilities: frozenset[str] | None,
) -> str | None:
    """Check the driver declares the capability token(s) its hook requires.

    A hook requires either one named token (``required_capability`` -- raster/vector's ``"read"``)
    or exactly one of a set (``exclusive_capabilities`` -- mesh's ``read_mesh`` / ``needs_mesh``).

    Args:
        declared: The driver's declared capability tokens.
        required_capability: A single token that must be declared, or ``None`` to skip.
        exclusive_capabilities: A set exactly one of which must be declared, or ``None`` to skip.

    Returns:
        The problem message, or ``None`` when the requirement is met.
    """
    if exclusive_capabilities is not None:
        present = sorted(declared & exclusive_capabilities)
        wanted = sorted(exclusive_capabilities)
        if not present:
            return f"declares none of {wanted}; a driver declares exactly one of them"
        if len(present) > 1:
            return f"declares {present}; a driver declares exactly one of {wanted}"
        return None
    if required_capability is not None and required_capability not in declared:
        return f"does not declare the required {required_capability!r} capability"
    return None


def _route_shape_problem(
    raw_suffixes: Any, raw_schemes: Any, *, require_schemes: bool
) -> str | None:
    """Check the ``suffixes`` / ``schemes`` attributes are the right shape and route somewhere.

    Args:
        raw_suffixes: The driver's ``suffixes`` attribute, unvalidated.
        raw_schemes: The driver's ``schemes`` attribute, unvalidated (``()`` when the hook has none).
        require_schemes: Whether the hook has schemes; when False, ``suffixes`` alone must be
            non-empty.

    Returns:
        The problem message, or ``None`` when the attributes are usable.
    """
    if not isinstance(raw_suffixes, (tuple, list, set, frozenset)):
        return (
            f"declares suffixes {raw_suffixes!r}; expected a tuple of lowercase, dot-prefixed "
            f"strings, e.g. ('.ext',)"
        )
    if require_schemes:
        if not isinstance(raw_schemes, (tuple, list, set, frozenset)):
            return (
                f"declares schemes {raw_schemes!r}; expected a tuple, e.g. ('scheme',)"
            )
        if not raw_suffixes and not raw_schemes:
            return "declares neither suffixes nor schemes, so nothing would route to it"
    elif not raw_suffixes:
        return "declares no suffixes, so nothing would route to it"
    return None


def _validate_tokens(
    driver: Any,
    declared: set,
    *,
    capabilities: frozenset[str],
    method_capabilities: Mapping[str, str],
    validate_preempts: bool,
    require_schemes: bool = True,
    required_capability: str | None = "read",
    exclusive_capabilities: frozenset[str] | None = None,
    base_methods: tuple[str, ...] = ("can_open", "read"),
) -> str | None:
    """Check the capability tokens and the suffix/scheme shapes, then defer to :func:`_validate_claims`.

    Args:
        driver: The loaded driver class to check.
        declared: Its capability tokens, already known to be a collection.
        capabilities: Every capability token the hook accepts.
        method_capabilities: Capability-token → promised-method mapping.
        validate_preempts: Whether to validate a ``preempts`` attribute.
        require_schemes: Whether a ``schemes`` attribute is required and routes (False for mesh).
        required_capability: A single token every driver must declare, or ``None`` when the
            requirement is expressed by ``exclusive_capabilities`` instead.
        exclusive_capabilities: When given, exactly one of these tokens must be declared; ``None``
            to skip this rule.
        base_methods: The methods required regardless of capabilities.

    Returns:
        The first problem message, or ``None``.
    """
    problem: str | None = None
    unknown = sorted(token for token in declared if token not in capabilities)
    raw_suffixes = getattr(driver, "suffixes", None)
    raw_schemes: Any = getattr(driver, "schemes", None) if require_schemes else ()
    capability_problem = _capability_requirement_problem(
        declared,
        required_capability=required_capability,
        exclusive_capabilities=exclusive_capabilities,
    )
    shape_problem = _route_shape_problem(
        raw_suffixes, raw_schemes, require_schemes=require_schemes
    )

    if unknown:
        problem = f"declares unknown capability token(s) {unknown}"
    elif capability_problem is not None:
        problem = capability_problem
    elif shape_problem is not None:
        problem = shape_problem
    else:
        problem = _validate_claims(
            driver,
            declared,
            tuple(raw_suffixes or ()),
            tuple(raw_schemes or ()),
            method_capabilities=method_capabilities,
            validate_preempts=validate_preempts,
            base_methods=base_methods,
        )
    return problem


def _validate_claims(
    driver: Any,
    declared: set,
    suffixes: tuple,
    schemes: tuple,
    *,
    method_capabilities: Mapping[str, str],
    validate_preempts: bool,
    base_methods: tuple[str, ...] = ("can_open", "read"),
) -> str | None:
    """Check suffix/scheme (and optional preempts) token validity and the promised methods.

    Args:
        driver: The loaded driver class.
        declared: Its capability tokens.
        suffixes: Its suffixes, already known to be a sequence.
        schemes: Its schemes, already known to be a sequence.
        method_capabilities: Capability-token → promised-method mapping.
        validate_preempts: Whether to validate a ``preempts`` attribute.
        base_methods: The methods required regardless of capabilities (prepended to the
            capability-promised methods before the callable check).

    Returns:
        The first problem message, or ``None``.
    """
    bad_suffix = [suffix for suffix in suffixes if not is_suffix_token(suffix)]
    bad_scheme = [scheme for scheme in schemes if not is_scheme_token(scheme)]
    expected = list(base_methods)
    expected.extend(
        method
        for token, method in method_capabilities.items()
        if token in declared and method not in expected
    )
    absent = [
        method for method in expected if not callable(getattr(driver, method, None))
    ]

    if bad_suffix:
        return (
            f"declares malformed suffix(es) {bad_suffix}; each must be a lowercase, dot-prefixed "
            f"string, e.g. '.ext'"
        )
    if bad_scheme:
        return (
            f"declares malformed scheme(s) {bad_scheme}; each must be a lowercase string without "
            f"'://', e.g. 'scheme'"
        )
    preempts_problem = _validate_preempts(driver) if validate_preempts else None
    if preempts_problem is not None:
        return preempts_problem
    if absent:
        return f"does not implement {absent}, which its capabilities {sorted(declared)} promise"
    return None


def _validate_preempts(driver: Any) -> str | None:
    """Check an optional ``preempts`` attribute's shape and tokens (raster hook only).

    Args:
        driver: The loaded driver class.

    Returns:
        A message when ``preempts`` is present but malformed, else ``None``.
    """
    raw_preempts = getattr(driver, "preempts", ())
    shape_bad = bool(raw_preempts) and (
        isinstance(raw_preempts, str)
        or not isinstance(raw_preempts, (tuple, list, set, frozenset))
    )
    if shape_bad:
        return (
            f"declares preempts {raw_preempts!r}; expected a tuple of suffixes/schemes, e.g. "
            f"('.safe',)"
        )
    if not raw_preempts:
        return None
    bad_preempt = [
        token
        for token in raw_preempts
        if not is_suffix_token(token) and not is_scheme_token(token)
    ]
    if bad_preempt:
        return (
            f"declares malformed preempts {bad_preempt}; each must be a lowercase dot-prefixed "
            f"suffix (e.g. '.safe') or a lowercase scheme (e.g. 'ee')"
        )
    return None


def declared_route_tokens(*values: Any) -> set[str]:
    """Union of :func:`lower_string_tokens` over several containers (e.g. suffixes + schemes).

    Args:
        *values: One or more ``suffixes`` / ``schemes`` attribute values.

    Returns:
        set[str]: Their combined lowercased string tokens, empty for malformed containers.
    """
    tokens: set[str] = set()
    for value in values:
        tokens |= lower_string_tokens(value)
    return tokens


#: Hostile inputs ``can_open`` must survive without raising — an empty string, an unknown path, a
#: non-string, and ``None`` all have to answer ``False`` (or at least a ``bool``), never raise.
_CAN_OPEN_PROBES: tuple[Any, ...] = ("", "no-such-source-xyz", 123, None)


def check_driver(
    driver: Any, *, validate: Callable[[Any], str | None], construct: bool = True
) -> list[str]:
    """Return every way a driver departs from a hook's contract.

    The reusable core of each hook's conformance kit (raster, vector, sampling, mesh). The caller
    passes its hook's static `validate` (which pins that hook's `api_version`, reserved names and
    capability tokens); this runs it first, then the behavioural probes static validation cannot
    see: `can_open` is callable, returns a `bool`, and never raises on a hostile input; and -- for
    a class-caching hook -- the driver builds with no arguments (as `read_file` dispatches it) and
    exposes a callable `read`.

    Args:
        driver: The driver to check. A class for the class-caching hooks (raster/vector/sampling);
            the constructed instance (or its class) for the mesh hook, which caches instances.
        validate: The hook's static validator (e.g. `pyramids.feature._drivers._validate`). The
            shared validator reads attributes and methods the same way on a class or an instance.
        construct: Whether the hook caches classes (`True`, the default) and so must build with no
            arguments and expose a callable `read`, or caches already-constructed instances
            (`False`, the mesh hook), for which that class-construction probe does not apply.

    Returns:
        A list of human-readable problems; empty when the driver conforms. The first entry, if any,
        is the static-claims problem discovery itself would reject on.
    """
    problems: list[str] = []
    static_problem = validate(driver)
    if static_problem is not None:
        problems.append(static_problem)
    can_open = getattr(driver, "can_open", None)
    if callable(can_open):
        problems.extend(_check_can_open(can_open))
    if construct:
        problems.extend(_check_constructible(driver))
    return problems


def _check_constructible(driver: Any) -> list[str]:
    """Check the driver builds with no arguments and the instance has a callable ``read``.

    ``read_file`` dispatches via ``driver_class()``, so a driver whose ``__init__`` needs an argument
    conforms statically yet raises ``TypeError`` at read time; the kit catches that here.

    Args:
        driver: The driver class to construct.

    Returns:
        A list with at most one problem: not no-arg constructible, or no callable ``read``.
    """
    problems: list[str] = []
    try:
        instance = driver()
    except Exception as error:  # noqa: BLE001 - a driver __init__ may fail in any way
        problems.append(
            f"cannot be constructed with no arguments: {error!r}; read_file dispatches via "
            f"driver_class()"
        )
    else:
        if not callable(getattr(instance, "read", None)):
            problems.append("the constructed driver has no callable read()")
    return problems


def _check_can_open(can_open: Any) -> list[str]:
    """Probe ``can_open`` with hostile inputs; it must return a ``bool`` and never raise.

    Args:
        can_open: The driver class's ``can_open`` classmethod.

    Returns:
        A list with at most one problem (the first probe that misbehaves).
    """
    problems: list[str] = []
    for probe in _CAN_OPEN_PROBES:
        try:
            result = can_open(probe)
        except Exception as error:  # noqa: BLE001 - the whole point is that it must not raise
            problems.append(
                f"can_open({probe!r}) raised {error!r}; can_open must never raise, it must "
                f"answer False for anything it does not recognise"
            )
            break
        if not isinstance(result, bool):
            problems.append(
                f"can_open({probe!r}) returned {result!r}; can_open must return a bool"
            )
            break
    return problems


def assert_driver_conforms(
    driver: Any,
    *,
    validate: Callable[[Any], str | None],
    kind: str,
) -> None:
    """Raise `AssertionError` when a driver violates its hook's contract.

    Args:
        driver: The driver class to check.
        validate: The hook's static validator.
        kind: The hook family, e.g. `raster` / `vector` / `sampling`; names the group in
            the message.

    Raises:
        AssertionError: The driver departs from the contract; the message lists every problem.
    """
    problems = check_driver(driver, validate=validate)
    if problems:
        raise AssertionError(
            f"{kind} driver does not conform to pyramids.{kind}_drivers:\n- "
            + "\n- ".join(problems)
        )


def load_driver(
    entry_point: EntryPoint,
    *,
    kind: str,
    validate: Callable[[Any], str | None],
    construct: bool,
) -> Any | None:
    """Load one driver from an entry point, skip-and-warn on any failure.

    The per-driver loader shared by every hook. It loads the class -- which must stay light, the
    heavy backend import belonging in the driver's own read method -- and skips it when its declared
    ``extra`` dependency is absent. The ``extra`` is read off the loaded class *before* any
    construction, so a driver that imports its backend in ``__init__`` is never run (and so never
    reported as broken) when that backend is missing. A hook that caches instances
    (``construct=True``) validates the constructed driver; one that caches classes validates the
    class without constructing it. Any failure -- a raising import, a raising constructor, or a
    contract problem -- is a warning and a skip, never an exception, so one bad plugin cannot break
    discovery for the rest.

    Args:
        entry_point: The entry point to resolve.
        kind: The hook label used in warnings (``"Raster"``, ``"Vector"`` or ``"Mesh"``).
        validate: The hook's contract check; returns a problem message, or ``None`` when usable.
        construct: Whether to construct the loaded class before validating and returning it.

    Returns:
        The usable driver -- the class, or an instance when ``construct`` -- or ``None`` when it was
        skipped (missing extra, a raising load/construct, or a contract problem).
    """
    try:
        loaded = entry_point.load()
        if extra_missing(getattr(loaded, "extra", None)):
            return None
        candidate = loaded() if construct else loaded
        problem = validate(candidate)
    except Exception as error:  # noqa: BLE001 - a plugin may fail in any way at all
        warnings.warn(
            f"{kind} driver {entry_point.name!r} ({entry_point.value}) could not be loaded and "
            f"was skipped: {error!r}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if problem is not None:
        warnings.warn(
            f"{kind} driver {entry_point.name!r} ({entry_point.value}) {problem}; it was skipped.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return candidate


def fill_registry(
    resolved: dict[str, Any],
    discovered: Iterable[EntryPoint],
    *,
    kind: str,
    validate: Callable[[Any], str | None],
    construct: bool,
) -> None:
    """Load every entry point in ``discovered`` into ``resolved``, keyed by driver name.

    The discovery fill loop shared by every hook. Each entry point is loaded through
    :func:`load_driver`; one that fails to load is skipped, and a name already present is kept (the
    first wins) with a warning, so discovery order settles a collision. A hook calls this with its
    re-entrancy marker already set, so a plugin that re-enters discovery from its own import or
    constructor observes ``resolved`` part-built rather than recursing.

    The hook passes ``discovered`` (its own ``entry_points(group=...)`` result) rather than a group
    name, so the ``entry_points`` call stays in the hook module. A test that patches the hook's
    ``entry_points`` to publish in-memory drivers therefore still drives discovery -- the documented
    injection seam -- which it would not if this function resolved the group itself.

    Args:
        resolved: The mapping to fill, in discovery order; a re-entrant call may see it part-built.
        discovered: The entry points to load, evaluated by the hook (``entry_points(group=...)``).
        kind: The hook label used in warnings (``"Raster"``, ``"Vector"`` or ``"Mesh"``).
        validate: The hook's contract check, passed through to :func:`load_driver`.
        construct: Whether to construct each driver, passed through to :func:`load_driver`.
    """
    for entry_point in discovered:
        driver = load_driver(
            entry_point, kind=kind, validate=validate, construct=construct
        )
        if driver is None:
            continue
        if driver.name in resolved:
            warnings.warn(
                f"{kind} driver name {driver.name!r} is registered twice; keeping the first and "
                f"skipping {entry_point.value}.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        resolved[driver.name] = driver
