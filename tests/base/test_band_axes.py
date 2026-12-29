"""`BandAxes`, which says what dimensions the bands of a raster run over (#2034)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from pyramids.base._band_axes import BandAxes, BandAxis

pytestmark = pytest.mark.core

LAYOUT = BandAxes.of(["t", "k"], [2, 3], {"t": [0.0, 6.0], "k": ["a", "b", "c"]})
KERNEL = BandAxes.of(["t", "k", "k"], [2, 3, 3], {"k": [1, 2, 3]})


def _labels(layout: BandAxes) -> list:
    """The labels of every axis, in storage order."""
    return [axis.labels for axis in layout.axes]


def test_the_views_of_a_layout():
    """Names, lengths, labels as lists, and how many bands there are."""
    assert (LAYOUT.names, LAYOUT.sizes, LAYOUT.band_count) == (("t", "k"), (2, 3), 6)
    assert LAYOUT.labels == {"t": [0.0, 6.0], "k": ["a", "b", "c"]}
    assert (BandAxes().names, BandAxes().sizes, BandAxes().band_count) == ((), (), 1)
    assert BandAxes().labels == {}


@pytest.mark.parametrize("given", [{}, {"t": None}, {"t": [1.0]}, {"other": [1, 2]}])
def test_labels_that_name_no_step_are_none(given):
    """A dimension without coordinates, or with those of another length."""
    assert BandAxes.of(["t"], [2], given).labels == {"t": None}


def test_nothing_of_a_layout_can_be_changed():
    """A result shares the layout of its source."""
    with pytest.raises(TypeError, match="item assignment"):
        LAYOUT.labels["t"] = None
    layout = BandAxes()
    with pytest.raises(FrozenInstanceError):
        layout.axes = LAYOUT.axes
    LAYOUT.labels["t"].append(99.0)
    LAYOUT.first_labels(6).append(99.0)
    assert LAYOUT.labels["t"] == [0.0, 6.0]


def test_labels_go_with_the_steps():
    """One axis cannot be built with labels of another length."""
    with pytest.raises(ValueError, match="'t' has 2 steps and 3 labels"):
        BandAxis("t", 2, (1, 2, 3))


def test_names_and_lengths_go_together():
    """A length for each name."""
    with pytest.raises(ValueError, match="zip"):
        BandAxes.of(["t", "k"], [2], {})


def test_cut_keeps_the_steps_in_the_order_given():
    """The other axis stays as it was, and so does the layout that was cut."""
    assert LAYOUT.cut(1, [2, 0]).labels == {"t": [0.0, 6.0], "k": ["c", "a"]}
    assert LAYOUT.cut(1, [2, 0]).sizes == (2, 2)
    assert LAYOUT.sizes == (2, 3)
    assert BandAxes.of(["t"], [2], {}).cut(0, [1]) == BandAxes.of(["t"], [1], {})


def test_two_axes_of_one_name_have_labels_each():
    """`labels` holds those of the first, which an operation along `k` works on."""
    row = KERNEL.cut(1, [2])
    assert _labels(row) == [None, (3,), (1, 2, 3)]
    assert row.labels == {"t": None, "k": [3]}
    assert _labels(row.without([1])) == [None, (1, 2, 3)]


def test_without_goes_by_position():
    """Nothing is removed when nothing is named."""
    assert LAYOUT.without([0]).names == ("k",)
    assert LAYOUT.without([0, 1]) == BandAxes()
    assert LAYOUT.without([]) == LAYOUT


def test_labelled_reaches_every_axis_that_the_labels_fit():
    """The axis that was cut keeps its one label, and `None` takes both away."""
    row = KERNEL.cut(1, [2])
    assert _labels(row.labelled({"k": [7, 8, 9]})) == [None, (3,), (7, 8, 9)]
    assert _labels(row.labelled({"k": None})) == [None, None, None]
    assert LAYOUT.labelled({"other": [1]}) == LAYOUT


def test_renamed_keeps_the_labels():
    """One name for each axis."""
    assert LAYOUT.renamed(["day", "k"]).labels["day"] == [0.0, 6.0]
    with pytest.raises(ValueError, match="zip"):
        LAYOUT.renamed(["day"])


@pytest.mark.parametrize(
    "bands, expected", [(6, [0.0, 6.0]), (0, [0.0, 6.0]), (5, None), (1, None)]
)
def test_the_first_labels_are_those_of_the_bands_there_are(bands, expected):
    """An operation on the raster may have dropped or added bands; 0 is not known yet."""
    assert LAYOUT.first_labels(bands) == expected
    assert BandAxes().first_labels(bands) is None
