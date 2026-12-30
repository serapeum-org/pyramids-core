"""Removing one axis of a dimension that a variable uses twice, as a kernel on `(t, k, k)` (#2122)."""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF

LEVELS = [1000.0, 850.0, 500.0]
TIMES = [0.0, 1.0]
#: Each value holds its time, its first level and its second level: 1 0850 0500 for `t=1`.
VALUES = np.broadcast_to(
    (
        1e8 * np.arange(2.0)[:, None, None]
        + 1e4 * np.array(LEVELS)[None, :, None]
        + np.array(LEVELS)[None, None, :]
    )[..., None, None],
    (2, 3, 3, 4, 5),
).copy()


def _store(values: np.ndarray, levels: list[float]) -> NetCDF:
    """`v` on `(t, k, k)`, both level axes on one dimension."""
    return NetCDF.from_array(
        values,
        geo_ref=GeoReference(geo=(30.0, 1.0, 0.0, 20.0, 0.0, -1.0), epsg=4326),
        variable_name="v",
        dims=ExtraDimensions(dims=[("t", TIMES), ("k", levels), ("k", levels)]),
    )


def _trapezoid(values: np.ndarray) -> np.ndarray:
    """The integral over the first level axis."""
    widths = np.diff(LEVELS[: values.shape[1]])[None, :, None, None, None]
    return ((values[:, 1:] + values[:, :-1]) / 2 * widths).sum(axis=1)


def _weights(one: NetCDF) -> np.ndarray:
    """A weight for each step of the first level axis."""
    sizes = getattr(one, "_band_dim_sizes", ()) or (2, 3, 3)
    return np.array([1.0, 3.0, 2.0])[: sizes[1]]


LABELS = np.array(LEVELS)
#: Each operation, and what NumPy makes of the same values.
OPERATIONS = {
    "isel": (lambda one: one.isel(k=1, drop=True), lambda v: v[:, 1]),
    "mean": (lambda one: one.reduce("k", "mean"), lambda v: v.mean(axis=1)),
    "max": (lambda one: one.reduce("k", "max"), lambda v: v.max(axis=1)),
    "median": (lambda one: one.reduce("k", "median"), lambda v: np.median(v, axis=1)),
    "argmax": (lambda one: one.argmax("k"), lambda v: v.argmax(axis=1)),
    "argmin": (lambda one: one.argmin("k"), lambda v: v.argmin(axis=1)),
    "idxmax": (lambda one: one.idxmax("k"), lambda v: LABELS[v.argmax(axis=1)]),
    "idxmin": (lambda one: one.idxmin("k"), lambda v: LABELS[v.argmin(axis=1)]),
    "integrate": (lambda one: one.integrate("k"), _trapezoid),
    "weighted": (
        lambda one: one.weighted(_weights(one), "k"),
        lambda v: np.average(v, axis=1, weights=[1.0, 3.0, 2.0][: v.shape[1]]),
    ),
}


@pytest.mark.parametrize("on", ["variable", "store"])
@pytest.mark.parametrize("name", OPERATIONS)
def test_the_other_axis_stays_with_its_labels(tmp_path, name, on):
    """Both names were dropped: `isel` gave 6 bands on `('t',)`, and the others raised."""
    operation, reference = OPERATIONS[name]
    expected = reference(VALUES)
    store = _store(VALUES, LEVELS)
    if on == "store":
        result = operation(store).get_variable("v")
    else:
        result = operation(store.get_variable("v"))
    result.to_file(tmp_path / "saved.nc")
    for one in (result, NetCDF.read_file(tmp_path / "saved.nc").get_variable("v")):
        assert (one._band_dim_names, one._band_dim_sizes) == (("t", "k"), (2, 3))
        np.testing.assert_allclose(one.read_array(), expected)
        assert list(one._band_dim_values_map["k"]) == LEVELS
        np.testing.assert_allclose(one.sel(k=850.0).read_array(), expected[:, 1:2])


@pytest.mark.parametrize("name", OPERATIONS)
def test_the_other_axis_stays_after_the_first_was_cut(tmp_path, name):
    """The labels of the cut axis were given to the other: 2 labels for 3 steps, and an error."""
    operation, reference = OPERATIONS[name]
    cut = _store(VALUES, LEVELS).get_variable("v").isel(k=[0, 1])
    result = operation(cut)
    result.to_file(tmp_path / "saved.nc")
    for one in (result, NetCDF.read_file(tmp_path / "saved.nc").get_variable("v")):
        assert (one._band_dim_names, one._band_dim_sizes) == (("t", "k"), (2, 3))
        np.testing.assert_allclose(one.read_array(), reference(VALUES[:, :2]))
        assert list(one._band_dim_values_map["k"]) == LEVELS


def test_a_fit_after_the_first_axis_was_cut():
    """This raised the same error."""
    cut = _store(VALUES, LEVELS).get_variable("v").isel(k=[0, 1])
    fitted = cut.polyfit("k", 1)
    assert (fitted._band_dim_names, fitted._band_dim_sizes) == (
        ("t", "degree", "k"),
        (2, 2, 3),
    )
    assert list(fitted._band_dim_values_map["k"]) == LEVELS
    np.testing.assert_allclose(fitted.sel(degree=1).read_array(), 1e4, rtol=1e-6)


@pytest.mark.parametrize(
    "change",
    [
        lambda one: one.isel(k=1).pad(k=1),
        lambda one: one.isel(k=[0, 1]).cumsum("k"),
        lambda one: one.isel(k=[0, 1]).diff("k"),
        lambda one: one.isel(k=1).interp(k=[1000.0, 850.0, 600.0]),
    ],
    ids=["pad", "cumsum", "diff", "interp"],
)
def test_two_axes_that_differ_are_not_given_the_same_labels(change):
    """`pad` made the first axis as long as the second again, and gave both `[nan, 850, nan]`."""
    variable = _store(VALUES, LEVELS).get_variable("v")
    with pytest.raises(ValueError, match="'k' names two axes|at least"):
        change(variable)


@pytest.mark.parametrize("on", ["variable", "store"])
def test_an_operation_that_keeps_the_steps_keeps_both_axes(on):
    """`cumsum` runs along the first, and both have the labels that they had."""
    store = _store(VALUES, LEVELS)
    if on == "store":
        summed = store.cumsum("k").get_variable("v")
    else:
        summed = store.get_variable("v").cumsum("k")
    assert summed._band_dim_names == ("t", "k", "k")
    assert [axis.labels for axis in summed._band_axes.axes[1:]] == [tuple(LEVELS)] * 2
    np.testing.assert_allclose(summed.read_array(), VALUES.cumsum(axis=1))


@pytest.mark.parametrize("on", ["variable", "store"])
def test_a_fit_replaces_the_first_axis_only(on):
    """`polyfit` puts its own dimension in the place of the one that it fits along."""
    store = _store(VALUES, LEVELS)
    if on == "store":
        fitted = store.polyfit("k", 1).get_variable("v")
    else:
        fitted = store.get_variable("v").polyfit("k", 1)
    assert fitted._band_dim_names == ("t", "degree", "k")
    assert list(fitted._band_dim_values_map["k"]) == LEVELS
    # The value grows by 1e4 for each unit of the first level.
    np.testing.assert_allclose(fitted.sel(degree=1).read_array(), 1e4, rtol=1e-6)


@pytest.mark.parametrize("on", ["variable", "store"])
def test_only_the_axis_that_was_cut_is_dropped(on):
    """With one level both axes have length one, and `isel` cuts the first."""
    values = VALUES[:, :1, :1]
    store = _store(values, LEVELS[:1])
    if on == "store":
        row = store.isel(k=0, drop=True).get_variable("v")
    else:
        row = store.get_variable("v").isel(k=0, drop=True)
    assert (row._band_dim_names, row._band_dim_sizes) == (("t", "k"), (2, 1))
    assert list(row._band_dim_values_map["k"]) == LEVELS[:1]
    np.testing.assert_array_equal(row.read_array().reshape(2, 1, 4, 5), values[:, 0])


def test_squeeze_takes_the_axes_of_length_one():
    """After `isel(k=1)` the first level axis has length one, and the second has not."""
    row = _store(VALUES, LEVELS).get_variable("v").isel(k=1).squeeze()
    assert (row._band_dim_names, row._band_dim_sizes) == (("t", "k"), (2, 3))
    np.testing.assert_array_equal(row.read_array(), VALUES[:, 1])
    assert list(row._band_dim_values_map["k"]) == LEVELS


@pytest.mark.parametrize("dim", [None, "k"])
@pytest.mark.parametrize("on", ["variable", "store"])
def test_squeeze_takes_both_axes_when_both_have_length_one(on, dim):
    """Nothing tells the two apart, and neither says anything."""
    values = VALUES[:, :1, :1]
    store = _store(values, LEVELS[:1])
    if on == "store":
        row = store.squeeze(dim).get_variable("v")
    else:
        row = store.get_variable("v").squeeze(dim)
    assert (row._band_dim_names, row._band_dim_sizes) == (("t",), (2,))
    np.testing.assert_array_equal(row.read_array(), values[:, 0, 0])


def test_two_dimensions_dropped_at_once():
    """One of them is used twice."""
    row = _store(VALUES, LEVELS).get_variable("v").isel(t=1, k=2, drop=True)
    assert (row._band_dim_names, row._band_dim_sizes) == (("k",), (3,))
    np.testing.assert_array_equal(row.read_array(), VALUES[1, 2])
    assert list(row._band_dim_values_map["k"]) == LEVELS
