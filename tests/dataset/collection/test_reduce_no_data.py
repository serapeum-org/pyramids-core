"""The reductions over time leave out the cells that hold the no-data number (#2193).

Marked `lazy`, so it runs only in the `e2e` environment, through the `mesh_lazy` row of `tests.yml`.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.dataset.collection import _gaps_to_nan

pytestmark = pytest.mark.lazy

_GEO = GeoReference(top_left_corner=(0.0, 1.0), cell_size=1.0, epsg=32618)
_DAYS = ["2022-06-01", "2022-06-02"]
#: Rain in mm. The second cell has no data on the second day, and the third one never has any.
_RAIN = [[1, 1, None], [10, None, None]]
_SUM = [11.0, 1.0, np.nan]


def _day(cells, dtype="float32", number=-9999, scale=None, path=None) -> Dataset:
    """One day of rain, with `number` in its gaps; `scale` packs the values, with an offset of 1."""
    stored = [
        number if mm is None else mm if scale is None else (mm - 1) / scale
        for mm in cells
    ]
    day = Dataset.from_array(
        np.array([stored], dtype=dtype), no_data_value=number, geo_ref=_GEO, path=path
    )
    if scale is not None:
        day.bands.scale = [scale]
        day.bands.offset = [1.0]
    return day


def _files(tmp_path, days) -> DatasetCollection:
    """A collection of files, one per entry of `days`, which are the arguments of `_day`."""
    paths = []
    for index, options in enumerate(days):
        paths.append(str(tmp_path / f"day{index}.tif"))
        _day(path=paths[-1], **options).close()
    return DatasetCollection.from_files(paths)


def _in_memory(*days: Dataset) -> DatasetCollection:
    """A collection of datasets that have no file."""
    return DatasetCollection(days[0], len(days), datasets=list(days))


@pytest.fixture(
    params=[
        "float32",
        "int16",
        "packed",
        "in memory",
        "packed in memory",
        pytest.param("zarr", marks=pytest.mark.zarr),
    ]
)
def rain(request, tmp_path) -> DatasetCollection:
    """The same two days of rain, stored in each of the ways that a collection reads."""
    options = {
        "int16": {"dtype": "int16"},
        "packed": {"dtype": "int16", "scale": 0.5},
        "packed in memory": {"dtype": "int16", "scale": 0.5},
    }.get(request.param, {})
    if "in memory" in request.param:
        stack = _in_memory(*(_day(cells, **options) for cells in _RAIN))
    else:
        stack = _files(tmp_path, [{"cells": cells, **options} for cells in _RAIN])
    if request.param == "zarr":
        stack.to_zarr(tmp_path / "rain.zarr")
        stack = DatasetCollection.from_zarr(tmp_path / "rain.zarr")
    return stack


def _cells(result) -> list[float]:
    """The cells of an array or a dataset as one list."""
    values = result.io.read_array() if isinstance(result, Dataset) else result
    return np.asarray(values, dtype="float64").ravel().tolist()


def _assert_cells(result, expected) -> None:
    """Compare cells, where NaN equals NaN."""
    np.testing.assert_allclose(_cells(result), expected, equal_nan=True)


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("sum", _SUM),
        ("mean", [5.5, 1.0, np.nan]),
        ("min", [1.0, 1.0, np.nan]),
        ("max", [10.0, 1.0, np.nan]),
        ("std", [4.5, 0.0, np.nan]),
        ("var", [20.25, 0.0, np.nan]),
    ],
)
def test_every_spelling_leaves_the_gaps_out(rain, op, expected):
    """The method, `reduce`, `groupby` and `resample` give the same three cells."""
    _assert_cells(getattr(rain, op)(), expected)
    _assert_cells(rain.reduce(op), expected)
    _assert_cells(getattr(rain.groupby(["june", "june"]), op)()["june"], expected)
    ((_, june),) = rain.resample(_DAYS, freq="1MS", op=op)
    _assert_cells(june, expected)


@pytest.mark.parametrize("op", ["median", "mode", "trend", "sens_slope"])
def test_the_other_operations_leave_the_gaps_out(rain, op):
    """A cell with one value has that median and mode, and no slope."""
    one_value = np.nan if op in ("trend", "sens_slope") else 1.0
    result = _cells(rain.reduce(op, times=_DAYS))
    assert result[0] == {"median": 5.5, "mode": 1.0}.get(op, 9.0)
    np.testing.assert_array_equal(result[1:], [one_value, np.nan])


def test_a_gap_makes_the_cell_a_gap_without_skipna(rain):
    """`skipna=False` gives NaN for a cell with a gap, and not the sum with the number."""
    expected = [11.0, np.nan, np.nan]
    _assert_cells(rain.sum(skipna=False), expected)
    _assert_cells(rain.groupby([0, 0]).sum(skipna=False)[0], expected)
    _assert_cells(rain.reduce("sum", skipna=False), expected)


def test_min_count_counts_no_gaps(rain):
    """A cell with one value of two is below a `min_count` of 2."""
    ((_, june),) = rain.resample(_DAYS, freq="1MS", op="sum", min_count=2)
    _assert_cells(june, [11.0, np.nan, np.nan])


def test_the_result_declares_the_gaps_it_holds(rain):
    """The gaps are NaN, so the no-data value is NaN and no longer -9999."""
    ((_, june),) = rain.resample(_DAYS, freq="1MS", op="sum")
    assert np.isnan(june.no_data_value[0]), f"got {june.no_data_value}"
    assert np.isnan(rain.reduce("mean").no_data_value[0])


@pytest.mark.parametrize("op", ["mean", "min", "std", "median", "trend"])
def test_a_cell_without_a_value_gives_no_warning(tmp_path, op):
    """Its NaN is the right answer, so numpy's remarks about it would only worry the user."""
    stack = _files(tmp_path, [{"cells": cells} for cells in _RAIN])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        stack.reduce(op, times=_DAYS)
        stack.resample(_DAYS, freq="1D", op=op)
        if op in ("mean", "min", "std"):
            getattr(stack.groupby(["june", "june"]), op)()


def test_an_overflow_is_still_reported():
    """Only numpy's remarks about cells without a value are kept quiet."""
    days = [_day([3e38, None]) for _ in range(2)]
    with pytest.warns(RuntimeWarning, match="overflow"):
        total = _in_memory(*days).sum()
    np.testing.assert_array_equal(total.ravel(), [np.inf, np.nan])


def test_data_keeps_the_number(tmp_path):
    """Only the reductions replace the number; `data` shows what the files hold."""
    stack = _files(tmp_path, [{"cells": cells} for cells in _RAIN])
    assert _cells(stack.data) == [1.0, 1.0, -9999.0, 10.0, -9999.0, -9999.0]


def test_every_band_has_its_own_number():
    """Band 2 marks its gaps with -1, which is a value in band 1."""
    bands = [[[[2.0, -9999.0, -1.0]], [[5.0, -1.0, 3.0]]], [[[2.0] * 3], [[1.0] * 3]]]
    days = [
        Dataset.from_array(np.array(day), no_data_value=[-9999.0, -1.0], geo_ref=_GEO)
        for day in bands
    ]
    _assert_cells(_in_memory(*days).sum(), [4.0, 2.0, 1.0, 6.0, 1.0, 4.0])


def test_every_file_has_its_own_number(tmp_path):
    """A file that declares no number has gaps where the number of the first file is."""
    stack = _files(
        tmp_path,
        [
            {"cells": [1, None, 3]},
            {"cells": [None, 20, 30], "number": -1},
            {"cells": [-9999, 200, 300], "number": None},
        ],
    )
    _assert_cells(stack.sum(), [1.0, 220.0, 333.0])


def test_a_sum_over_nothing_is_a_gap_in_a_stack_of_nan():
    """It was 0, which reads as no rain."""
    days = [_day([1, np.nan], number=np.nan), _day([np.nan, np.nan], number=np.nan)]
    _assert_cells(_in_memory(*days).sum(), [1.0, np.nan])


def test_whole_numbers_without_gaps_stay_whole_numbers():
    """A stack that declares no number has no gaps, so its sum needs no NaN."""
    stack = _in_memory(*(_day([1, 2], dtype="int32", number=None) for _ in range(2)))
    total = stack.sum()
    assert np.issubdtype(total.dtype, np.integer), f"got {total.dtype}"
    assert total.ravel().tolist() == [2, 4]


def test_a_block_knows_which_bands_it_holds():
    """dask may split a cube by band, and the second block starts at the second number."""
    band = np.array([[-9999.0, -1.0]])
    day = Dataset.from_array(np.stack([band, band]), geo_ref=_GEO)
    cube = _in_memory(day, day).data.rechunk({1: 1})
    found = np.isnan(np.asarray(_gaps_to_nan(cube, [-9999.0, -1.0])))
    assert found[0].tolist() == [[[True, False]], [[False, True]]]
    assert found[1].tolist() == found[0].tolist()


def test_a_number_that_float32_rounds_is_still_a_gap(tmp_path):
    """-9999.9 is -9999.900390625 in a `float32` file."""
    days = [{"cells": cells, "number": -9999.9} for cells in _RAIN]
    _assert_cells(_files(tmp_path, days).sum(), _SUM)


def test_the_given_array_is_not_changed():
    """The gaps are written into a copy."""
    stored = np.array([[[1.0, -9999.0]]])
    assert np.isnan(_gaps_to_nan(stored, [-9999.0])[0, 0, 1])
    assert stored.tolist() == [[[1.0, -9999.0]]]


def test_the_graph_can_be_sent_to_a_worker(tmp_path):
    """A worker gets the graph pickled, so nothing in it may depend on this process."""
    stack = _files(tmp_path, [{"cells": cells} for cells in _RAIN])
    sent = pickle.loads(pickle.dumps(stack._time_cube(nan_gaps=True)))
    np.testing.assert_array_equal(np.isnan(np.asarray(sent[1, 0, 0])), [0, 1, 1])
