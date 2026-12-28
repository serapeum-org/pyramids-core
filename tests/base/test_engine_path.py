"""One resolver for a dotted operation path, used by all three places that dispatch by name (#2060)."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from shapely.geometry import Point

from pyramids.base._engine_path import call_operation, resolve_operation
from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.collection import _named_op
from pyramids.feature import FeatureCollection
from pyramids.netcdf import NetCDFBase
from pyramids.processing import registry
from pyramids.processing.pipeline import Pipeline
from pyramids.processing.runner import run
from pyramids.processing.schema import ToolMetadata

pytestmark = pytest.mark.core

GRID = GeoReference(top_left_corner=(0, 2), cell_size=1.0, epsg=4326)


@pytest.fixture
def raster() -> Dataset:
    """A 2 x 3 raster of ones."""
    return Dataset.from_array(np.ones((2, 3), dtype="float32"), geo_ref=GRID)


@pytest.fixture
def container() -> NetCDFBase:
    """A NetCDF container with one variable, `t`."""
    return NetCDFBase.from_array(
        np.ones((2, 2, 3), dtype="float32"), geo_ref=GRID, variable_name="t"
    )


@pytest.fixture
def misspelled_tool():
    """A registered tool whose method does not exist."""
    tool = ToolMetadata("typo", "Dataset", "Dataset", method="spatial.corp")
    registry.register(tool)
    yield tool.name
    del registry._REGISTRY[tool.name]


class TestResolveOperation:
    """What a path leads to, and what is said when it leads nowhere."""

    @pytest.mark.parametrize(
        "path", ["spatial.crop", "analysis.stats", "plot", "io.read_array"]
    )
    def test_it_finds_what_attribute_access_finds(self, raster, path):
        """A dotted path or a plain name, as `operator.attrgetter` reads it."""
        found = resolve_operation(raster, path)
        expected = raster
        for name in path.split("."):
            expected = getattr(expected, name)
        assert found.__func__ is expected.__func__

    @pytest.mark.parametrize(
        "path, said",
        [
            ("spatial.corp", "`spatial` has no 'corp'. Did you mean 'crop'?"),
            ("spatail.crop", "it has no 'spatail'. Did you mean 'spatial'?"),
            ("crop", "it has no 'crop'."),
            ("spatial.", "`spatial` has no ''."),
        ],
    )
    def test_a_wrong_path_is_named(self, raster, path, said):
        """With the object, the part that is wrong, and the accessors there are."""
        with pytest.raises(AttributeError) as refusal:
            resolve_operation(raster, path)
        message = str(refusal.value)
        assert message.startswith(f"Dataset has no operation {path!r}: {said}")
        assert message.endswith(
            "The accessors of Dataset are analysis, bands, cell, cog, georef, glyph, io, "
            "spatial, terrain, vector."
        )

    def test_a_path_that_stops_at_an_accessor_is_refused(self, raster):
        """`"spatial"` leads to an engine, and an engine cannot be called."""
        with pytest.raises(TypeError, match="'spatial' of Dataset is not an operation"):
            resolve_operation(raster, "spatial")

    def test_an_error_inside_an_accessor_is_not_reworded(self):
        """The name is right there; what failed is the code behind it."""

        class Broken:
            @property
            def io(self):
                return self.missing

        owner = Broken()
        with pytest.raises(AttributeError, match="has no attribute 'missing'"):
            resolve_operation(owner, "io.read_array")

    def test_a_feature_collection_lists_no_accessors(self):
        """It has none, and the indexers it inherits from pandas are not offered as such."""
        features = FeatureCollection(geometry=[Point(0, 0)], crs=4326)
        with pytest.raises(AttributeError) as refusal:
            resolve_operation(features, "buffr")
        assert str(refusal.value) == (
            "FeatureCollection has no operation 'buffr': it has no 'buffr'. "
            "Did you mean 'buffer'?"
        )


class TestCallOperation:
    """The form that goes into a dask graph."""

    def test_an_option_may_have_any_name(self):
        """Its own parameters are positional only, so they cannot take one from the operation."""

        class Echo:
            def echo(self, **options):
                return options

        options = {"owner": 1, "path": 2, "self_": 3}
        assert call_operation(Echo(), "echo", **options) == options

    def test_it_pickles_by_reference(self):
        """A worker imports it by name, so it must not be a method or a closure."""
        assert pickle.loads(pickle.dumps(call_operation)) is call_operation
        assert pickle.loads(pickle.dumps(resolve_operation)) is resolve_operation


class TestEveryCallSiteSaysWhatIsWrong:
    """The three places that dispatch by name."""

    MESSAGE = r"has no operation 'spatial.corp': `spatial` has no 'corp'"

    def test_a_collection(self, raster):
        """Each timestep of a stack-wide operation."""
        per_step = _named_op("spatial.corp")
        with pytest.raises(AttributeError, match=self.MESSAGE):
            per_step(raster, True)

    def test_a_pipeline_step(self, raster, misspelled_tool):
        """A tool registered with a method that does not exist."""
        pipeline = Pipeline([(misspelled_tool, {})])
        with pytest.raises(AttributeError, match=self.MESSAGE):
            run(pipeline, raster, on_error="raise")

    def test_a_container(self, container):
        """Each variable of a container-wide operation."""
        with pytest.raises(AttributeError, match=self.MESSAGE):
            container._apply_to_all_variables("spatial.corp", {})
