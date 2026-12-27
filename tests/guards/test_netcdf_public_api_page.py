"""Guard: `docs/reference/netcdf/public-api.md` states what `NetCDFBase` really has (#2027).

The page gives exact member counts and indexes every public member. Its guard used to look for each
right number anywhere on the page, so a second sentence with a wrong one passed beside it. It also
never compared names, and the page came to list ten members that no longer existed. Each count is
now a claim the page makes once, and the indexed names are compared with the class.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pyramids.dataset import Dataset
from pyramids.dataset.abstract_dataset import RasterBase
from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.netcdf import _joins_cubes

pytestmark = pytest.mark.core

DOCS = Path(__file__).parents[2] / "docs" / "reference"
PAGE = DOCS / "netcdf" / "public-api.md"


def _public(cls: type) -> set[str]:
    """The public names `cls` declares in its own body."""
    return {name for name in vars(cls) if not name.startswith("_")}


def _kinds() -> dict[str, int]:
    """How many of `NetCDFBase`'s own public members are of each kind."""
    counts = {"methods": 0, "properties": 0, "classmethods": 0, "staticmethod": 0}
    for name in _public(NetCDFBase):
        value = vars(NetCDFBase)[name]
        if isinstance(value, property):
            counts["properties"] += 1
        elif isinstance(value, classmethod):
            counts["classmethods"] += 1
        elif isinstance(value, staticmethod):
            counts["staticmethod"] += 1
        elif callable(value) or isinstance(value, _joins_cubes):
            # `concat` / `merge` are a descriptor rather than a plain function, so they are not
            # `callable` themselves; they are methods to a caller.
            counts["methods"] += 1
    return counts


def _claims() -> list[tuple[str, int]]:
    """Every count the page states, as a pattern and the number reflection gives for it."""
    own = _public(NetCDFBase)
    inherited = {name for name in dir(NetCDFBase) if not name.startswith("_")} - own
    from_dataset = _public(Dataset) - own
    from_raster_base = _public(RasterBase) - own - from_dataset
    return [
        (r"(\d+) in all\b", len(own)),
        *((rf"(\d+) {kind}\b", count) for kind, count in _kinds().items()),
        (r"further (\d+) public members\b", len(inherited)),
        (r"(\d+) of those are declared\b", len(from_dataset)),
        (r"remaining (\d+) come from\b", len(from_raster_base)),
    ]


def _contradictions(text: str) -> list[str]:
    """The claims `text` does not make exactly once with the right number.

    Args:
        text: The page.

    Returns:
        list[str]: One line per wrong, repeated or missing claim, plus one for any other number
            in the paragraphs that state the counts.
    """
    flat = " ".join(text.split())
    claims = _claims()
    problems = [
        f"{pattern!r}: the page says {found or 'nothing'}, reflection gives {expected}"
        for pattern, expected in claims
        if (found := re.findall(pattern, flat)) != [str(expected)]
    ]
    counting = [
        paragraph
        for paragraph in re.split(r"\n\s*\n", text)
        if any(re.search(pattern, " ".join(paragraph.split())) for pattern, _ in claims)
    ]
    numbers = [int(n) for part in counting for n in re.findall(r"\b\d+\b", part)]
    expected_numbers = [expected for _, expected in claims]
    if numbers != expected_numbers:
        problems.append(
            f"the paragraphs that state the counts hold the numbers {numbers}, not exactly "
            f"{expected_numbers}"
        )
    return problems


def _indexed(text: str) -> set[str]:
    """The members the page's tables index, from each row's first cell.

    A cell may hold several (`lon` / `x`). An expression such as `nc[name]` or
    `nc.variables.set()` is not a member of the class and is skipped.
    """
    cells = [line.split("|")[1] for line in text.splitlines() if line.startswith("|")]
    return {
        name
        for cell in cells
        for name in re.findall(r"`(\w+)(?:\(\))?`", cell)
        if name != "Member"
    }


def test_the_page_states_each_count_once_and_right():
    """Every count matches reflection, and nothing beside it says otherwise."""
    problems = _contradictions(PAGE.read_text(encoding="utf-8"))
    assert not problems, f"{PAGE.name} is out of date:\n" + "\n".join(problems)


@pytest.mark.parametrize(
    "sentence",
    [
        "147 of those are declared in `Dataset`'s own body.",
        "The remaining 15 come from `RasterBase`.",
        "There are 140 in all.",
    ],
)
def test_a_second_contradicting_sentence_is_caught(sentence: str):
    """The right sentence elsewhere on the page does not excuse a wrong one."""
    text = PAGE.read_text(encoding="utf-8")
    assert _contradictions(f"{text}\n\n{sentence}\n")


def test_the_page_indexes_the_members_the_class_has():
    """A member swapped for another keeps the count, so the names are compared too."""
    indexed = _indexed(PAGE.read_text(encoding="utf-8"))
    declared = _public(NetCDFBase)
    assert indexed == declared, (
        f"{PAGE.name} lists {sorted(indexed - declared)}, which NetCDFBase does not declare, and "
        f"leaves out {sorted(declared - indexed)}. Fix the row in the table it belongs in."
    )


@pytest.mark.parametrize(
    "member", ["where", "fillna", "isnull", "notnull", "equals", "identical"]
)
def test_the_missing_data_members_are_indexed_on_the_dataset_page(member: str):
    """These six are reached through `.analysis`, so the Dataset page carries their rows."""
    page = DOCS / "dataset" / "analysis.md"
    # A table row, not a passing mention: its leading cell and its trailing pipe.
    rows = [
        line
        for line in page.read_text(encoding="utf-8").splitlines()
        if line.startswith(f"| `ds.analysis.{member}") and line.rstrip().endswith("|")
    ]
    assert len(rows) == 1, (
        f"{member} needs exactly one row in the missing-data table of {page.name}; "
        f"found {len(rows)}."
    )
    described = rows[0].split("|")[2].strip()
    assert len(described) > 20, f"{member}'s row says {described!r}, which is no help."
