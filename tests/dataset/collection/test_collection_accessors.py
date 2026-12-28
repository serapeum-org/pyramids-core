"""`DatasetCollection` exposes five accessor engines.

A collection gets its own stack-aware engines `dc.spatial` / `dc.io` / `dc.glyph` / `dc.analysis` /
`dc.series`, and no others. `dc.series` carries the whole time axis: reduction, selection and the
analytics, which it owns (#2087).
"""

import inspect
import pickle

import numpy as np
import pytest

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.collection import (
    DatasetCollection,
    _ColAnalysis,
    _ColGlyph,
    _ColIO,
    _ColSeries,
    _ColSpatial,
)

#: What `dc.series` holds the code of. Its other members take `*args, **kwargs` and call the collection.
OWNED = sorted(
    name
    for name, member in vars(_ColSeries).items()
    if not name.startswith("_") and "args" not in inspect.signature(member).parameters
)


@pytest.fixture
def cube(three_files) -> DatasetCollection:
    return DatasetCollection.from_files(three_files)


def test_five_accessors_have_the_right_engine_types(cube: DatasetCollection):
    assert isinstance(cube.spatial, _ColSpatial)
    assert isinstance(cube.io, _ColIO)
    assert isinstance(cube.glyph, _ColGlyph)
    assert isinstance(cube.analysis, _ColAnalysis)
    assert isinstance(cube.series, _ColSeries)


def test_only_the_five_engines_are_exposed(cube: DatasetCollection):
    for absent in ("bands", "cog", "georef", "cell", "vector", "terrain"):
        assert not hasattr(cube, absent), absent


@pytest.mark.parametrize(
    "engine, methods",
    [
        ("spatial", ("align", "crop", "to_crs")),
        ("io", ("to_file", "to_zarr", "to_netcdf", "close")),
        ("glyph", ("plot", "animate")),
        ("analysis", ("apply", "merge", "clip")),
        (
            "series",
            ("mean", "std", "sum", "min", "max", "var", "first", "last", "groupby"),
        ),
    ],
)
def test_engine_methods_are_callable(cube, engine, methods):
    acc = getattr(cube, engine)
    for m in methods:
        assert callable(getattr(acc, m)), f"{engine}.{m}"


def test_series_first_matches_the_flat_method(cube: DatasetCollection):
    np.testing.assert_array_equal(
        np.asarray(cube.series.first().io.read_array()),
        np.asarray(cube.first().io.read_array()),
    )


def test_series_head_matches_the_flat_method(cube: DatasetCollection):
    np.testing.assert_array_equal(
        np.asarray(cube.series.head(2)), np.asarray(cube.head(2))
    )


def test_series_owns_the_analytics_along_time():
    """The running total of 1, 2, 4 is 1, 3, 7 in both spellings."""
    template = Dataset.from_array(
        np.zeros((2, 2), "float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999.0,
    )
    stack = DatasetCollection.from_dataset(template, 3)
    stack.values = np.stack([np.full((2, 2), v, "float32") for v in (1.0, 2.0, 4.0)])
    assert stack.series.cumsum().values[:, 0, 0].tolist() == [1.0, 3.0, 7.0]
    assert stack.cumsum().values[:, 0, 0].tolist() == [1.0, 3.0, 7.0]


@pytest.mark.parametrize("name", OWNED)
def test_a_method_of_the_collection_hands_every_argument_to_series(
    cube: DatasetCollection, monkeypatch, name
):
    """Each one arrives under its own name, and the engine's answer comes back untouched."""
    signature = inspect.signature(getattr(_ColSeries, name))
    given = {parameter: object() for parameter in list(signature.parameters)[1:]}

    def record(*args, **kwargs):
        return signature.bind(*args, **kwargs).arguments

    monkeypatch.setattr(_ColSeries, name, record)
    received = getattr(cube, name)(**given)
    assert isinstance(received.pop("self"), _ColSeries)
    assert received == given


def test_an_engine_of_a_collection_from_files_survives_pickling(
    cube: DatasetCollection,
):
    """So does a bound method, which is how a dask graph would carry one to a worker (#2066)."""
    engine, head = pickle.loads(pickle.dumps((cube.series, cube.series.head)))
    np.testing.assert_array_equal(engine.head(2), cube.head(2))
    np.testing.assert_array_equal(head(2), cube.head(2))
