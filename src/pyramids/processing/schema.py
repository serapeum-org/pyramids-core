"""Self-describing tool/parameter schema for the processing registry.

A :class:`ToolMetadata` describes one pyramids op made addressable by name: which
object it runs on (``input_type``), what it produces (``output_type``), and its
parameters. Each :class:`Parameter` carries a tagged ``parameter_type`` plus the
metadata the pipeline layer needs — a default, whether it is optional, and
whether its value can be serialized into a portable pipeline file.

This schema is the single source of truth for CLI help, pipeline validation, and
serialization-safety (see ADR 0007).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

#: Type tags a Parameter may declare.
PARAMETER_TYPES = frozenset(
    {
        "Raster",
        "Vector",
        "NewFile",
        "Float",
        "Integer",
        "Boolean",
        "String",
        "Field",
        "OptionList",
        "CRS",
    }
)

#: Param types whose value can be written into a pipeline YAML by value.
_SERIALIZABLE_TYPES = frozenset(
    {"Float", "Integer", "Boolean", "String", "Field", "OptionList", "NewFile"}
)

#: Param types that may restrict their value to a fixed set of ``choices``.
_CHOICE_TYPES = frozenset({"OptionList", "Integer"})

#: Object types a tool can be invoked on.
INPUT_TYPES = frozenset({"Dataset", "FeatureCollection"})

#: Types a tool may return; "Array" ops are numpy arrays the runner wraps into a Dataset.
OUTPUT_TYPES = frozenset({"Dataset", "FeatureCollection", "Array"})


@dataclass(frozen=True)
class Parameter:
    """Describe a single tool parameter.

    Args:
        name: The keyword-argument name passed to the underlying op.
        parameter_type: One of :data:`PARAMETER_TYPES`.
        default: Display-only default shown in ``help``. The runner passes only the
            parameters a step supplies, so this value is never itself applied — the
            *runtime* default is always whatever the underlying method uses. Set it
            to **mirror** that method's real default so ``help`` advertises the true
            value (e.g. ``"nearest neighbor"`` for a resampling ``method``); leave it
            ``None`` only when the method's default is dynamic or unknown.
        optional: Whether the parameter may be omitted.
        description: Human-readable help text.
        choices: Allowed values for an ``"OptionList"`` or ``"Integer"`` parameter.
        serializable: Override for whether the value can be serialized; when
            ``None`` it is derived from ``parameter_type``.
        deprecated_for: When set, this parameter is a deprecated alias for the
            parameter it names — kept declared so an old spec still validates, but
            translated to the canonical name (with a ``DeprecationWarning``) at the
            pipeline boundary. ``None`` for an ordinary parameter.

    Raises:
        ValueError: If ``parameter_type`` is unknown or ``choices`` is given for a
            parameter of any other type than ``OptionList``/``Integer``.
    """

    name: str
    parameter_type: str
    default: Any = None
    optional: bool = True
    description: str = ""
    choices: tuple[str, ...] | tuple[int, ...] | None = None
    serializable: bool | None = None
    deprecated_for: str | None = None

    def __post_init__(self) -> None:
        if self.parameter_type not in PARAMETER_TYPES:
            raise ValueError(
                f"unknown parameter_type {self.parameter_type!r} for parameter "
                f"{self.name!r}; valid: {sorted(PARAMETER_TYPES)}"
            )
        if self.choices is not None and self.parameter_type not in _CHOICE_TYPES:
            raise ValueError(
                f"parameter {self.name!r}: choices are only valid for an "
                f"'OptionList' or 'Integer' parameter_type, not {self.parameter_type!r}"
            )

    @property
    def is_serializable(self) -> bool:
        """Whether a value for this parameter can be written to a pipeline file."""
        if self.serializable is not None:
            result = self.serializable
        else:
            result = self.parameter_type in _SERIALIZABLE_TYPES
        return result

    def is_value_serializable(self, value: Any) -> bool:
        """Whether a *specific* value for this parameter can be written to a file.

        Type-level :attr:`is_serializable` is the answer for every parameter whose
        serializability does not depend on the value. A ``"CRS"`` parameter is the
        exception: an EPSG code (``int``) or a WKT/PROJ/authority string round-trips
        through YAML, but an in-memory ``pyproj``/``osr`` object does not — so it is
        judged per value, keeping ``to_yaml`` from writing a file it cannot read back.

        Args:
            value: The value supplied for the parameter.

        Returns:
            ``True`` if this value can be serialized into a pipeline file.
        """
        if self.parameter_type == "CRS":
            result = isinstance(value, (int, str)) and not isinstance(value, bool)
        else:
            result = self.is_serializable
        return result

    def validate(self, value: Any) -> None:
        """Validate ``value`` against this parameter's type.

        Args:
            value: The value supplied for the parameter.

        Raises:
            ValueError: If ``value`` does not match ``parameter_type`` (this is what
                rejects a numpy array / mask / callable handed to a scalar param).
        """
        pt = self.parameter_type
        ok = True
        if pt == "Float":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif pt == "Integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif pt == "Boolean":
            ok = isinstance(value, bool)
        elif pt in {"String", "Field"}:
            ok = isinstance(value, str)
        elif pt == "OptionList":
            ok = isinstance(value, str)
        elif pt == "NewFile":
            ok = isinstance(value, (str, os.PathLike))
        elif pt == "CRS":
            # Any CRS form the engine's `sr_from_user_input` accepts: an EPSG code
            # (int), a WKT/PROJ/authority string, or a pyproj/osr object. Only None
            # or a bool is categorically not a CRS; a malformed string/code is left
            # for the engine to reject at reprojection time with a GDAL/PROJ message.
            ok = value is not None and not isinstance(value, bool)
        # Raster/Vector accept an object or a path; left permissive, flagged non-serializable.
        if self.choices is not None:
            ok = ok and value in self.choices
        if not ok:
            expected = pt if self.choices is None else f"one of {list(self.choices)}"
            raise ValueError(
                f"parameter {self.name!r} expects {expected}, got "
                f"{type(value).__name__} ({value!r})"
            )

    def coerce(self, raw: str) -> Any:
        """Coerce a raw CLI string into this parameter's type.

        Public API kept for a future CLI ``--set key=value`` path; not yet wired
        into a shipped command (the ``run`` subcommand reads typed parameters from YAML).

        Args:
            raw: The string value from the command line.

        Returns:
            The value converted to the parameter's Python type.

        Raises:
            ValueError: If ``raw`` cannot be converted (e.g. a non-numeric string
                for a ``"Float"`` parameter, or a value outside ``choices``).
        """
        pt = self.parameter_type
        if pt == "Float":
            result: Any = float(raw)
        elif pt == "Integer":
            result = int(raw)
        elif pt == "Boolean":
            low = raw.strip().lower()
            if low in {"1", "true", "yes", "on"}:
                result = True
            elif low in {"0", "false", "no", "off"}:
                result = False
            else:
                raise ValueError(f"parameter {self.name!r}: {raw!r} is not a boolean")
        else:
            result = raw
        if self.choices is not None and result not in self.choices:
            raise ValueError(
                f"parameter {self.name!r}: {raw!r} not in {list(self.choices)}"
            )
        return result

    def help(self) -> str:
        """Render a one-line CLI/help description of this parameter."""
        flag = "optional" if self.optional else "required"
        default = "" if self.default is None else f", default={self.default!r}"
        choices = "" if self.choices is None else f" {list(self.choices)}"
        desc = f" — {self.description}" if self.description else ""
        return f"{self.name} ({self.parameter_type}{choices}, {flag}{default}){desc}"


@dataclass(frozen=True)
class ToolMetadata:
    """Describe one named, addressable pyramids op.

    Args:
        name: The tool name used in a pipeline and on the CLI.
        input_type: The object the tool runs on — ``"Dataset"`` or
            ``"FeatureCollection"``.
        output_type: The object type the tool produces.
        parameters: The tool's parameters.
        description: Human-readable summary.
        method: The method name on the input object; defaults to ``name``.

    Raises:
        ValueError: If ``input_type``/``output_type`` are not valid object types or a
            parameter name is duplicated.
    """

    name: str
    input_type: str
    output_type: str
    parameters: tuple[Parameter, ...] = ()
    description: str = ""
    method: str | None = None

    def __post_init__(self) -> None:
        if self.input_type not in INPUT_TYPES:
            raise ValueError(
                f"tool {self.name!r}: input_type must be one of "
                f"{sorted(INPUT_TYPES)}, got {self.input_type!r}"
            )
        if self.output_type not in OUTPUT_TYPES:
            raise ValueError(
                f"tool {self.name!r}: output_type must be one of "
                f"{sorted(OUTPUT_TYPES)}, got {self.output_type!r}"
            )
        seen = [p.name for p in self.parameters]
        if len(seen) != len(set(seen)):
            raise ValueError(f"tool {self.name!r}: duplicate parameter names in {seen}")
        declared = set(seen)
        for param in self.parameters:
            if (
                param.deprecated_for is not None
                and param.deprecated_for not in declared
            ):
                raise ValueError(
                    f"tool {self.name!r}: parameter {param.name!r} is a deprecated alias "
                    f"for {param.deprecated_for!r}, which is not a declared parameter"
                )

    @property
    def method_name(self) -> str:
        """The method this tool invokes on its input object."""
        return self.method or self.name

    def param(self, name: str) -> Parameter | None:
        """Return the :class:`Parameter` named ``name`` (or ``None``)."""
        found = None
        for param in self.parameters:
            if param.name == name:
                found = param
                break
        return found

    def normalize_parameters(
        self, parameters: dict[str, Any]
    ) -> tuple[dict[str, Any], list[Parameter]]:
        """Translate every deprecated-alias parameter to its canonical name.

        An alias (a :class:`Parameter` whose ``deprecated_for`` is set) is replaced
        by the canonical parameter it points at — e.g. ``to_epsg`` becomes ``crs`` —
        so the runner dispatches to the engine with the name the method actually
        uses and never triggers the engine's own deprecated-keyword path. The
        caller emits one deprecation per returned alias, attributing the warning to
        the spec author rather than to a pyramids frame (issue #1753).

        Args:
            parameters: The supplied ``{name: value}`` mapping. Not mutated.

        Returns:
            ``(normalized, applied)``: a copy of ``parameters`` with each alias
            renamed to its canonical parameter, and the list of alias
            :class:`Parameter` objects that were translated (in declaration order).

        Raises:
            ValueError: If both a deprecated alias and its canonical name are
                supplied for the same parameter.
        """
        normalized = dict(parameters)
        applied: list[Parameter] = []
        for param in self.parameters:
            if param.deprecated_for is None or param.name not in normalized:
                continue
            canonical = param.deprecated_for
            if canonical in parameters:
                raise ValueError(
                    f"tool {self.name!r}: pass either {canonical!r} or its deprecated "
                    f"alias {param.name!r}, not both"
                )
            normalized[canonical] = normalized.pop(param.name)
            applied.append(param)
        return normalized, applied

    def help(self) -> str:
        """Render a multi-line help block describing the tool and its parameters."""
        lines = [f"{self.name} ({self.input_type} -> {self.output_type})"]
        if self.description:
            lines.append(f"  {self.description}")
        if self.parameters:
            lines.append("  parameters:")
            lines.extend(f"    {p.help()}" for p in self.parameters)
        else:
            lines.append("  parameters: (none)")
        return "\n".join(lines)


def validate_parameters(
    tool: ToolMetadata, parameters: dict[str, Any], *, for_serialization: bool = False
) -> None:
    """Validate a parameter mapping against a tool's schema.

    Args:
        tool: The tool whose schema ``parameters`` must satisfy.
        parameters: The supplied ``{name: value}`` mapping.
        for_serialization: When ``True``, additionally reject any value whose
            parameter is not pipeline-serializable (arrays, masks, callables,
            in-memory ``Raster``/``Vector`` objects) so ``to_yaml`` never writes a
            file that cannot be loaded back.

    Raises:
        ValueError: If a parameter is unknown, a value fails its type check, a
            non-serializable value is supplied under ``for_serialization``, or a
            required parameter is missing.
    """
    known = {p.name: p for p in tool.parameters}
    for key, value in parameters.items():
        try:
            param = known[key]
        except KeyError as exc:
            raise ValueError(
                f"tool {tool.name!r}: unknown parameter {key!r}; valid: {sorted(known)}"
            ) from exc
        param.validate(value)
        if for_serialization and not param.is_value_serializable(value):
            raise ValueError(
                f"tool {tool.name!r}: parameter {key!r} ({param.parameter_type}) is not "
                "pipeline-serializable and cannot be written to a pipeline file"
            )
    # A required parameter is satisfied by its canonical name OR by any deprecated alias
    # that points at it, so an old spec spelling the alias (e.g. `to_epsg` for `crs`)
    # validates instead of failing the missing-required check.
    satisfied = set(parameters)
    for key in parameters:
        # Every key is known here (the loop above raised on any unknown one), so the
        # lookup is a plain Parameter, not Optional.
        alias = known[key]
        if alias.deprecated_for is not None:
            satisfied.add(alias.deprecated_for)
    missing = [
        p.name for p in tool.parameters if not p.optional and p.name not in satisfied
    ]
    if missing:
        raise ValueError(
            f"tool {tool.name!r}: missing required parameter(s): {missing}"
        )
