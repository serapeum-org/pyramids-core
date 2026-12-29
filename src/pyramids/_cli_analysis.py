"""The analysis verbs that `pyramids raster` and `pyramids mesh analysis` have in common.

Nine verbs run the same analysis on a raster and on a mesh: `slope`, `aspect`, `hillshade`, `focal-mean`,
`focal-std`, `sieve`, `cluster`, `contour` and `proximity`. Each is one row of :data:`ANALYSIS_VERBS`, which names
the engine method both kinds of data have and says how the verb reads on each side. What differs between the two
kinds is a :class:`DataModel`: how a file is read, which option picks the band or the variable, and how computed
values become a file again.

One function declares the verbs and one runs them, so the two sides cannot come to handle an existing output or a
wrong band or variable name in different ways.
"""

from __future__ import annotations

import argparse
import enum
import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pyramids._cli_shared import (
    HELP_DRIVER,
    HELP_DST_VECTOR,
    HELP_JSON,
    HELP_OVERWRITE,
    emit,
    info_print,
    map_lookup_errors,
    refuse_existing,
    resolve_vector_driver,
)
from pyramids.base._terrain import (
    DEFAULT_HILLSHADE_ALTITUDE,
    DEFAULT_HILLSHADE_AZIMUTH,
)


class Result(enum.Enum):
    """What an engine method returns, and so how a verb writes it.

    Attributes:
        VALUES: One value per cell or face, to be put back on the source grid.
        MODEL: A raster or mesh that can be written as it is.
        FEATURES: Vector features. The verb gains `--driver`.
        LABELS: One label per cell and their number. The verb gains `--json`.
    """

    VALUES = "values"
    MODEL = "model"
    FEATURES = "features"
    LABELS = "labels"


@dataclass(frozen=True)
class Argument:
    """One command-line argument, and the engine keyword that takes its value.

    Attributes:
        flag: The argument as typed, such as `"--units"`, or the name of a positional.
        keyword: The keyword of the engine method. `None` means the same name as `flag`.
        options: Further keywords of `add_argument`, `help` included.
        convert: Turns the parsed value into the engine's form.

    Examples:
        - A width in cells that the engine takes as a radius:
            ```python
            >>> import argparse
            >>> from pyramids._cli_analysis import Argument
            >>> width = Argument(
            ...     "--window-width", "radius", {"type": int}, convert=lambda n: n // 2
            ... )
            >>> parser = argparse.ArgumentParser()
            >>> width.add_to(parser)
            >>> args = parser.parse_args(["--window-width", "5"])
            >>> {width.keyword: width.read(args)}
            {'radius': 2}

            ```
    """

    flag: str
    keyword: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    convert: Callable[[Any], Any] | None = None

    def add_to(self, parser: argparse._ActionsContainer) -> None:
        """Declare the argument on `parser`, which may be an argument group.

        Args:
            parser: The parser or group to extend.
        """
        parser.add_argument(self.flag, **self.options)

    def read(self, args: argparse.Namespace) -> Any:
        """Return the parsed value, in the engine's form.

        Args:
            args: The parsed arguments.

        Returns:
            Any: The value to pass to the engine.
        """
        value = getattr(args, self.dest)
        return value if self.convert is None else self.convert(value)

    @property
    def dest(self) -> str:
        """The attribute of the parsed arguments that holds the value."""
        return self.flag.lstrip("-").replace("-", "_")


@dataclass(frozen=True)
class Side:
    """How a verb reads on one kind of data.

    Attributes:
        help: What the verb does there, as shown in the list of verbs.
        result: What the engine method returns there.
        arguments: Arguments the verb has on this side only.
        one_of: Arguments of which exactly one must be given.
        output_help: Describes the output, where the usual sentence does not fit.
        selects: Whether the verb works on one band or variable of the user's choice.
    """

    help: str
    result: Result = Result.VALUES
    arguments: tuple[Argument, ...] = ()
    one_of: tuple[Argument, ...] = ()
    output_help: str | None = None
    selects: bool = True


@dataclass(frozen=True)
class AnalysisVerb:
    """One analysis, offered for rasters and for meshes.

    Attributes:
        name: The verb as typed.
        engine: The method both kinds of data have, as `"<engine>.<method>"`.
        raster: How the verb reads under `pyramids raster`.
        mesh: How it reads under `pyramids mesh analysis`.
        arguments: Arguments both sides take.
    """

    name: str
    engine: str
    raster: Side
    mesh: Side
    arguments: tuple[Argument, ...] = ()


@dataclass(frozen=True)
class DataModel:
    """What the analysis verbs need to know about rasters, or about meshes.

    Attributes:
        side: The field of :class:`AnalysisVerb` that describes this kind of data.
        source: The positional argument that names the input file.
        output_help: Describes the output file.
        selector: The option that picks the band or the variable.
        read_file: Opens the input file.
        put_back: Puts computed values on the grid of the source. Takes the source, the
            values, the name of the analysis and the value of the selector, which is
            `None` for a verb without one.
    """

    side: str
    source: Argument
    output_help: str
    selector: Argument
    read_file: Callable[[str], Any]
    put_back: Callable[[Any, Any, str, Any], Any]


def _contour_levels(levels: list[float] | None) -> int | list[float] | None:
    """Return `--levels` as the mesh engine takes it: one number is a count of levels.

    Args:
        levels: The parsed `--levels`.

    Returns:
        int | list[float] | None: The count, the levels themselves, or `None` when the
            option was left out.

    Examples:
        - One number asks for that many levels, and several are the levels:
            ```python
            >>> from pyramids._cli_analysis import _contour_levels
            >>> _contour_levels([4.0])
            4
            >>> _contour_levels([5.0, 10.0])
            [5.0, 10.0]

            ```
    """
    if levels is not None and len(levels) == 1:
        result: int | list[float] | None = int(levels[0])
    else:
        result = levels
    return result


RADIUS = Argument(
    "--radius",
    options={
        "type": int,
        "default": 1,
        "help": "window radius in cells (default: 1)",
    },
)
RINGS = Argument(
    "--rings",
    options={
        "type": int,
        "default": 1,
        "help": "neighbourhood radius in rings (default: 1)",
    },
)

ANALYSIS_VERBS = (
    AnalysisVerb(
        "slope",
        "terrain.slope",
        raster=Side("surface slope of a DEM"),
        mesh=Side("per-face slope magnitude"),
        arguments=(
            Argument(
                "--units",
                options={
                    "default": "degrees",
                    "choices": ("degrees", "radians"),
                    "help": "slope units (default: degrees)",
                },
            ),
        ),
    ),
    AnalysisVerb(
        "aspect",
        "terrain.aspect",
        raster=Side("down-slope compass direction of a DEM"),
        mesh=Side("per-face aspect (clockwise from north)"),
    ),
    AnalysisVerb(
        "hillshade",
        "terrain.hillshade",
        raster=Side("shaded relief of a DEM"),
        mesh=Side("per-face shaded relief"),
        arguments=(
            Argument(
                "--azimuth",
                options={
                    "type": float,
                    "default": DEFAULT_HILLSHADE_AZIMUTH,
                    "help": f"light azimuth in degrees (default: {DEFAULT_HILLSHADE_AZIMUTH:g})",
                },
            ),
            Argument(
                "--altitude",
                options={
                    "type": float,
                    "default": DEFAULT_HILLSHADE_ALTITUDE,
                    "help": f"light altitude in degrees (default: {DEFAULT_HILLSHADE_ALTITUDE:g})",
                },
            ),
        ),
    ),
    AnalysisVerb(
        "focal-mean",
        "analysis.focal_mean",
        raster=Side("moving-window neighbourhood mean", arguments=(RADIUS,)),
        mesh=Side("k-ring neighbourhood mean", arguments=(RINGS,)),
    ),
    AnalysisVerb(
        "focal-std",
        "analysis.focal_std",
        raster=Side(
            "moving-window neighbourhood standard deviation", arguments=(RADIUS,)
        ),
        mesh=Side("k-ring neighbourhood standard deviation", arguments=(RINGS,)),
    ),
    AnalysisVerb(
        "sieve",
        "analysis.sieve",
        raster=Side(
            "drop pixel clumps below a size threshold",
            result=Result.MODEL,
            arguments=(
                Argument(
                    "--threshold",
                    options={
                        "type": int,
                        "required": True,
                        "help": "minimum clump size in pixels",
                    },
                ),
                Argument(
                    "--connectedness",
                    options={
                        "type": int,
                        "default": 4,
                        "choices": (4, 8),
                        "help": "pixel connectivity: 4 (default) or 8",
                    },
                ),
            ),
        ),
        mesh=Side(
            "drop value-connected groups below a size",
            result=Result.MODEL,
            arguments=(
                Argument(
                    "--threshold",
                    options={
                        "type": int,
                        "required": True,
                        "help": "minimum group size to keep",
                    },
                ),
            ),
        ),
    ),
    AnalysisVerb(
        "cluster",
        "vector.cluster",
        raster=Side(
            "label connected cells within a value range",
            result=Result.LABELS,
            output_help="destination label raster path",
            selects=False,
        ),
        mesh=Side(
            "label connected faces whose values fall in a range", result=Result.MODEL
        ),
        arguments=(
            Argument(
                "--lower",
                keyword="lower_bound",
                options={
                    "type": float,
                    "required": True,
                    "help": "lower bound of the value range",
                },
            ),
            Argument(
                "--upper",
                keyword="upper_bound",
                options={
                    "type": float,
                    "required": True,
                    "help": "upper bound of the value range",
                },
            ),
        ),
    ),
    AnalysisVerb(
        "contour",
        "vector.contour",
        raster=Side(
            "trace iso-value contours into a vector file",
            result=Result.FEATURES,
            one_of=(
                Argument(
                    "--interval",
                    options={
                        "type": float,
                        "help": "spacing between contour levels (anchored at --base)",
                    },
                ),
                Argument(
                    "--fixed-levels",
                    options={
                        "nargs": "+",
                        "type": float,
                        "help": "explicit levels to contour",
                    },
                ),
            ),
            arguments=(
                Argument(
                    "--base",
                    options={
                        "type": float,
                        "default": 0.0,
                        "help": "level the interval is anchored to (default: 0)",
                    },
                ),
                Argument(
                    "--attribute",
                    options={
                        "default": "elev",
                        "help": "elevation attribute name (default: elev)",
                    },
                ),
                Argument(
                    "--polygonize",
                    options={
                        "action": "store_true",
                        "help": "emit filled polygons between levels instead of lines",
                    },
                ),
            ),
        ),
        mesh=Side(
            "trace iso-value contour lines to a vector",
            result=Result.FEATURES,
            arguments=(
                Argument(
                    "--levels",
                    keyword="fixed_levels",
                    options={
                        "nargs": "+",
                        "type": float,
                        "help": "a single level count, or several explicit levels "
                        "(default: 10)",
                    },
                    convert=_contour_levels,
                ),
            ),
        ),
    ),
    AnalysisVerb(
        "proximity",
        "analysis.proximity",
        raster=Side(
            "distance-to-target raster",
            result=Result.MODEL,
            arguments=(
                Argument(
                    "--target-values",
                    options={
                        "nargs": "+",
                        "type": int,
                        "help": "pixel values that count as targets "
                        "(default: every non-zero pixel)",
                    },
                ),
                Argument(
                    "--distance-units",
                    options={
                        "choices": ["GEO", "PIXEL"],
                        "default": "GEO",
                        "help": "measure distance in georeferenced units (GEO) or "
                        "pixels (PIXEL)",
                    },
                ),
                Argument(
                    "--max-distance",
                    options={
                        "type": float,
                        "help": "stop searching beyond this distance",
                    },
                ),
                Argument(
                    "--nodata",
                    options={
                        "type": float,
                        "help": "no-data value, also filling pixels beyond "
                        "--max-distance",
                    },
                ),
            ),
        ),
        mesh=Side(
            "topological hop distance to target faces",
            arguments=(
                Argument(
                    "--target-faces",
                    options={
                        "nargs": "+",
                        "type": int,
                        "required": True,
                        "help": "0-based face indices to measure distance from",
                    },
                ),
            ),
            selects=False,
        ),
    ),
)


def _engine_arguments(verb: AnalysisVerb, model: DataModel) -> tuple[Argument, ...]:
    """Return the arguments of `verb` whose values go to the engine, in `--help` order.

    Args:
        verb: The verb.
        model: The kind of data.

    Returns:
        tuple[Argument, ...]: What only this side takes, what both take, then the
            selector.
    """
    side: Side = getattr(verb, model.side)
    selector = (model.selector,) if side.selects else ()
    return (*side.one_of, *verb.arguments, *side.arguments, *selector)


def _run(verb: AnalysisVerb, model: DataModel, args: argparse.Namespace) -> int:
    """Run one analysis verb: read, call the engine, write.

    Args:
        verb: The verb.
        model: The kind of data it runs on.
        args: The parsed arguments.

    Returns:
        int: `0` on success.
    """
    side: Side = getattr(verb, model.side)
    refuse_existing(args.output, args.overwrite)
    options = {}
    if side.result is Result.FEATURES:
        options["driver"] = resolve_vector_driver(args.output, args.driver)
    source = model.read_file(getattr(args, model.source.dest))
    engine, method = verb.engine.split(".")
    keywords = {
        argument.keyword or argument.dest: argument.read(args)
        for argument in _engine_arguments(verb, model)
    }
    count = None
    with map_lookup_errors():
        result = getattr(getattr(source, engine), method)(**keywords)
        if side.result is Result.LABELS:
            result, count = result[0], int(result[1])
        if side.result in (Result.VALUES, Result.LABELS):
            selected = model.selector.read(args) if side.selects else None
            result = model.put_back(source, result, method, selected)
    writer = result if side.result is Result.FEATURES else result.io
    writer.to_file(args.output, **options)
    if count is not None and args.json:
        emit(args, {"output": args.output, "count": count})
    elif count is not None:
        info_print(args, f"wrote {args.output} ({count} cluster label(s))")
    else:
        info_print(args, f"wrote {args.output}")
    return 0


def add_analysis_verbs(sub: argparse._SubParsersAction, model: DataModel) -> None:
    """Declare every verb of :data:`ANALYSIS_VERBS` for one kind of data.

    Args:
        sub: The action to register the verbs on.
        model: The kind of data they run on.
    """
    for verb in ANALYSIS_VERBS:
        side: Side = getattr(verb, model.side)
        features = side.result is Result.FEATURES
        parser = sub.add_parser(verb.name, help=side.help)
        model.source.add_to(parser)
        parser.add_argument(
            "output",
            help=HELP_DST_VECTOR if features else side.output_help or model.output_help,
        )
        if side.one_of:
            group = parser.add_mutually_exclusive_group(required=True)
            for argument in side.one_of:
                argument.add_to(group)
        for argument in _engine_arguments(verb, model)[len(side.one_of) :]:
            argument.add_to(parser)
        if features:
            parser.add_argument(
                "--driver",
                help=HELP_DRIVER,
            )
        if side.result is Result.LABELS:
            parser.add_argument("--json", action="store_true", help=HELP_JSON)
        parser.add_argument("--overwrite", action="store_true", help=HELP_OVERWRITE)
        parser.set_defaults(func=functools.partial(_run, verb, model))
