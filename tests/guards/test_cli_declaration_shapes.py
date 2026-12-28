"""Guard: a flag that every CLI verb shares is declared the same way on each of them.

The checks walk the parser the CLI really builds, with the walker that applies the config file, so a flag that a
shared helper declares counts the same as one typed in the verb's own module.

- `--json` comes with `--format csv` and `--format table`. 84 verbs do not have them yet. They are listed below,
  and the list may only get shorter (#2079).
- `--bbox` takes four numbers, minx miny maxx maxy, under one set of names (#2080). `MINX MINY MAXX MAXY` was kept
  because 22 of the 24 verbs used it, and because `WEST SOUTH EAST NORTH` is wrong for a box in projected units,
  which `collection merge` and `collection crop` accept.
- A verb that writes to a path the user names has `--overwrite` (#2083).
"""

from __future__ import annotations

import argparse

import pytest

from pyramids import cli
from pyramids._cli_config import _iter_subparsers

pytestmark = pytest.mark.core

_DESTINATIONS = {"output", "dst", "out"}
_BBOX_SHAPE = (4, float, ("MINX", "MINY", "MAXX", "MAXY"))

# Verbs that offer `--json` without `--format csv` and `--format table`. Remove a verb once it prints through
# `emit` in every format and calls `mark_format_support`. Do not add one.
_JSON_WITHOUT_FORMAT = frozenset(
    {
        "collection info",
        "mesh advanced active-mask",
        "mesh advanced connected-components",
        "mesh advanced get",
        "mesh advanced items",
        "mesh advanced keys",
        "mesh advanced masked-values",
        "mesh advanced sparse-adjacency",
        "mesh advanced values",
        "mesh analysis count-domain-cells",
        "mesh analysis domain-area",
        "mesh analysis footprint",
        "mesh analysis histogram",
        "mesh analysis sample",
        "mesh analysis sample-line",
        "mesh analysis sample-point",
        "mesh analysis sample-random",
        "mesh analysis stats",
        "mesh analysis weighted",
        "mesh analysis zonal-stats",
        "mesh info",
        "mesh inspect aspect-ratios",
        "mesh inspect dim-values",
        "mesh inspect summary",
        "nc export dict",
        "nc import open-mf",
        "nc info",
        "nc inspect curvilinear-coords",
        "nc inspect dim-values",
        "nc inspect metadata",
        "nc inspect summary",
        "nc inspect time-values",
        "raster advanced band-color",
        "raster advanced band-units",
        "raster advanced blocks",
        "raster advanced cell-coords",
        "raster advanced checksum",
        "raster advanced color-table",
        "raster advanced get-attribute-table",
        "raster advanced get-band-by-color",
        "raster advanced mask-flags",
        "raster advanced point",
        "raster advanced read-overview-array",
        "raster advanced rowcol",
        "raster advanced same-grid",
        "raster advanced transect",
        "raster advanced xy",
        "raster bounds",
        "raster cell-area",
        "raster cluster",
        "raster cog create",
        "raster cog validate",
        "raster count-domain-cells",
        "raster data-extent",
        "raster domain-area",
        "raster extract",
        "raster footprint",
        "raster get-metadata",
        "raster histogram",
        "raster info",
        "raster sample",
        "raster stats",
        "raster zonal-stats",
        "stac search",
        "vector advanced frechet-distance",
        "vector advanced hausdorff-distance",
        "vector advanced hilbert-distance",
        "vector advanced minimum-clearance",
        "vector export geo-dict",
        "vector inspect count-coordinates",
        "vector inspect count-geometries",
        "vector inspect count-interior-rings",
        "vector inspect estimate-utm",
        "vector inspect feature-count",
        "vector inspect feature-info",
        "vector inspect is-valid-reason",
        "vector inspect list-layers",
        "vector inspect schema",
        "vector tess distance",
        "vector tess geodesic-area",
        "vector tess geodesic-azimuth",
        "vector tess geodesic-distance",
        "vector tess geodesic-length",
        "vector tess get-coordinates",
    }
)


@pytest.fixture(scope="module")
def verbs() -> dict[str, argparse.ArgumentParser]:
    """Map the command path of every verb to its parser, without the verbs of installed plugins."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "load_plugin_commands", lambda sub: None)
        parser = cli._build_parser()
    return {
        " ".join(path): verb
        for path, verb in _iter_subparsers(parser)
        if not any(isinstance(a, argparse._SubParsersAction) for a in verb._actions)
    }


def _declares(verb: argparse.ArgumentParser, flag: str) -> bool:
    """Return whether `verb` has the option `flag`."""
    return any(flag in action.option_strings for action in verb._actions)


def _lacks_formats(verb: argparse.ArgumentParser) -> bool:
    """Return whether `verb` offers `--json` without `--format csv` and `--format table`."""
    return _declares(verb, "--json") and not verb.get_default("supports_format")


def _misses_overwrite(verb: argparse.ArgumentParser) -> bool:
    """Return whether `verb` writes to a path the user names and has no `--overwrite`."""
    writes = any(action.dest in _DESTINATIONS for action in verb._actions)
    return writes and not _declares(verb, "--overwrite")


def _bbox_shapes(verb: argparse.ArgumentParser) -> list[tuple]:
    """Return `(nargs, type, metavar)` of each `--bbox` that `verb` declares."""
    return [
        (action.nargs, action.type, action.metavar)
        for action in verb._actions
        if "--bbox" in action.option_strings
    ]


class TestJsonComesWithFormat:
    """`--json` promises the other machine-readable formats."""

    def test_no_new_verb_offers_json_alone(self, verbs):
        """A verb that is not on the list supports `--format csv` and `--format table` too.

        Args:
            verbs: Every verb of the CLI.
        """
        found = {name for name, verb in verbs.items() if _lacks_formats(verb)}
        added = sorted(found - _JSON_WITHOUT_FORMAT)
        assert not added, (
            f"these verbs offer `--json` but reject `--format csv` and `--format table`. Print "
            f"the result with `emit` and call `mark_format_support` on the parser: {added}"
        )

    def test_the_list_holds_no_verb_that_is_done(self, verbs):
        """A verb that gained the formats, or is gone, leaves the list.

        Args:
            verbs: Every verb of the CLI.
        """
        found = {name for name, verb in verbs.items() if _lacks_formats(verb)}
        done = sorted(_JSON_WITHOUT_FORMAT - found)
        assert not done, f"remove these verbs from `_JSON_WITHOUT_FORMAT`: {done}"

    def test_a_verb_with_the_formats_offers_json(self, verbs):
        """The reverse holds on every verb.

        Args:
            verbs: Every verb of the CLI.
        """
        found = sorted(
            name
            for name, verb in verbs.items()
            if verb.get_default("supports_format") and not _declares(verb, "--json")
        )
        assert not found, (
            f"these verbs support `--format` but have no `--json`: {found}"
        )


class TestBoundingBox:
    """`--bbox` is the same four numbers in the same order on every verb."""

    def test_every_bbox_has_the_same_shape(self, verbs):
        """Four floats, named `MINX MINY MAXX MAXY`.

        Args:
            verbs: Every verb of the CLI.
        """
        shapes = {
            name: shape for name, verb in verbs.items() for shape in _bbox_shapes(verb)
        }
        assert len(shapes) >= 20, f"only {len(shapes)} verbs with `--bbox` were found"
        odd = {name: shape for name, shape in shapes.items() if shape != _BBOX_SHAPE}
        assert not odd, (
            f"`--bbox` takes nargs=4, type=float and the names {_BBOX_SHAPE[2]}: {odd}"
        )


class TestOverwrite:
    """No verb replaces a file without being told to."""

    def test_every_verb_that_writes_has_overwrite(self, verbs):
        """A verb with an output path has the flag that `refuse_existing` asks for.

        Args:
            verbs: Every verb of the CLI.
        """
        writing = [
            name
            for name, verb in verbs.items()
            if any(action.dest in _DESTINATIONS for action in verb._actions)
        ]
        assert len(writing) >= 400, f"only {len(writing)} writing verbs were found"
        missing = [
            f"pyramids {name}" for name in writing if _misses_overwrite(verbs[name])
        ]
        assert not missing, (
            f"these verbs write to a path the user names but have no `--overwrite`. Declare it "
            f"and call `refuse_existing` before anything is read: {missing}"
        )


class TestTheChecksCanFail:
    """Each rule reports a verb that breaks it."""

    @staticmethod
    def _verb(*flags: str, **options) -> argparse.ArgumentParser:
        """Return a parser with one argument.

        Args:
            *flags: Name or option strings of the argument.
            **options: Further `add_argument` options.
        """
        parser = argparse.ArgumentParser()
        parser.add_argument(*flags, **options)
        return parser

    def test_json_without_format_is_reported(self):
        """`--json` alone is reported, and not once the parser is marked."""
        verb = self._verb("--json", action="store_true")
        assert _lacks_formats(verb)
        verb.set_defaults(supports_format=True)
        assert not _lacks_formats(verb)

    @pytest.mark.parametrize(
        "flags", [("output",), ("dst",), ("out",), ("--output",), ("--out", "-o")]
    )
    def test_a_destination_without_overwrite_is_reported(self, flags):
        """Each way of naming the destination counts.

        Args:
            flags: Name or option strings of the destination.
        """
        verb = self._verb(*flags)
        assert _misses_overwrite(verb)
        verb.add_argument("--overwrite", action="store_true")
        assert not _misses_overwrite(verb)

    @pytest.mark.parametrize(
        "options",
        [
            {"nargs": 4, "type": float, "metavar": ("WEST", "SOUTH", "EAST", "NORTH")},
            {"nargs": 4, "type": int, "metavar": _BBOX_SHAPE[2]},
            {"type": float},
        ],
        ids=["names", "type", "count"],
    )
    def test_another_bbox_shape_is_reported(self, options):
        """A box with other names, another type or another count differs from the agreed one.

        Args:
            options: How the box is declared.
        """
        assert _bbox_shapes(self._verb("--bbox", **options)) != [_BBOX_SHAPE]
