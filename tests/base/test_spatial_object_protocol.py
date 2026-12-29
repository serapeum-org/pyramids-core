"""Tests for the :class:`pyramids.base.protocols.SpatialObject` protocol.

both :class:`pyramids.dataset.Dataset` and
:class:`pyramids.feature.FeatureCollection` implement the shared
`SpatialObject` protocol, so callers can write generic code that
accepts either a raster or a vector.
"""

from __future__ import annotations

import importlib
import inspect
import pickle
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

import pyramids.dataset
from pyramids.base.georeference import GeoReference
from pyramids.base.protocols import LazySpatialObject, SpatialObject
from pyramids.dataset import Dataset, DatasetCollection
from pyramids.feature import FeatureCollection, SamplingDataset
from pyramids.netcdf import MeshDataset, NetCDF, NetCDFBase, Variable

pytestmark = pytest.mark.core

IN_THE_CONTRACT = (
    Dataset,
    FeatureCollection,
    NetCDFBase,
    NetCDF,
    Variable,
    MeshDataset,
)
"""The classes that are declared to be a `SpatialObject`, as its docstring lists them (#2110)."""

LEFT_OUT = (DatasetCollection, SamplingDataset)
"""The classes that are left out on purpose: they hold several spatial objects each."""


def _members(protocol: type) -> set[str]:
    """What a protocol without a base protocol declares, read alike on every Python version."""
    declared = {*protocol.__annotations__, *vars(protocol)}
    return {name for name in declared if not name.startswith("_")}


def _documented(protocol: type) -> list[str]:
    """The members that the docstring of a protocol lists, in order."""
    text = inspect.getdoc(protocol)
    listed = text[
        text.index("Attributes / properties:") : text.index("Because this is")
    ]
    return re.findall(r"^    (\w+)\b.*:$", listed, flags=re.MULTILINE)


@pytest.fixture
def fc() -> FeatureCollection:
    """A simple FeatureCollection with one polygon in EPSG:32636."""
    gdf = gpd.GeoDataFrame(
        {"v": [1]},
        geometry=[box(500000.0, 3400000.0, 510000.0, 3410000.0)],
        crs="EPSG:32636",
    )
    return FeatureCollection(gdf)


@pytest.fixture
def ds() -> Dataset:
    """A small in-memory Dataset in EPSG:32636."""
    src = Dataset.create(
        rows=10,
        columns=10,
        dtype="float32",
        bands=1,
        no_data_value=-9999.0,
        geo_ref=GeoReference(
            cell_size=1000.0, top_left_corner=(500000.0, 3410000.0), epsg=32636
        ),
    )
    src.raster.GetRasterBand(1).WriteArray(np.ones((10, 10), dtype=np.float32))
    return src


class TestSpatialObjectProtocol:
    """Both Dataset and FeatureCollection satisfy SpatialObject."""

    def test_feature_collection_is_spatial_object(self, fc: FeatureCollection):
        """`isinstance(fc, SpatialObject)` is True at runtime."""
        assert isinstance(fc, SpatialObject)

    def test_dataset_is_spatial_object(self, ds: Dataset):
        """`isinstance(ds, SpatialObject)` is True at runtime."""
        assert isinstance(ds, SpatialObject)

    def test_both_expose_epsg(self, fc: FeatureCollection, ds: Dataset):
        """Both types expose `epsg` as the same kind of value."""
        assert fc.epsg == 32636
        assert ds.epsg == 32636

    def test_both_expose_total_bounds(self, fc: FeatureCollection, ds: Dataset):
        """Both types expose `total_bounds` as [minx, miny, maxx, maxy]."""
        fc_bounds = np.asarray(fc.total_bounds)
        ds_bounds = np.asarray(ds.total_bounds)
        assert fc_bounds.shape == (4,)
        assert ds_bounds.shape == (4,)
        # FC bounds match the box we built.
        assert np.allclose(fc_bounds, [500000.0, 3400000.0, 510000.0, 3410000.0])
        # Dataset bbox reflects its geotransform (10 cols × 10 rows × 1000m).
        assert np.allclose(ds_bounds, [500000.0, 3400000.0, 510000.0, 3410000.0])

    def test_both_expose_top_left_corner(self, fc: FeatureCollection, ds: Dataset):
        """Both types expose `top_left_corner` as [minx, maxy]."""
        fc_tl = list(fc.top_left_corner)
        ds_tl = list(ds.top_left_corner)
        assert fc_tl == [500000.0, 3410000.0]
        assert ds_tl == [500000.0, 3410000.0]

    def test_generic_consumer_accepts_both(self, fc: FeatureCollection, ds: Dataset):
        """A function typed against SpatialObject accepts both classes.

        This is the real value of the protocol — users can write
        cross-type utilities without importing both concrete classes.
        """

        def epsg_of(obj: SpatialObject) -> int | None:
            return obj.epsg

        assert epsg_of(fc) == 32636
        assert epsg_of(ds) == 32636


class TestSpatialObjectNegative:
    """Objects missing required attributes must NOT be SpatialObjects."""

    def test_plain_string_is_not_spatial_object(self):
        assert not isinstance("not spatial", SpatialObject)

    def test_dict_is_not_spatial_object(self):
        assert not isinstance({"epsg": 4326}, SpatialObject)

    def test_plain_geodataframe_is_spatial_object_only_when_attrs_present(self):
        """A plain GeoDataFrame does not have `epsg` / `top_left_corner`.

        So it does NOT satisfy the protocol even though it has
        `total_bounds` / `to_file` / `read_file` / `plot`.
        """
        plain = gpd.GeoDataFrame(
            {"v": [1]},
            geometry=[box(0, 0, 1, 1)],
            crs="EPSG:4326",
        )
        assert not isinstance(plain, SpatialObject)


class TestWhoIsInTheContract:
    """Which classes are a `SpatialObject`, and what the protocol says about it (#2110)."""

    @pytest.mark.parametrize("cls", IN_THE_CONTRACT, ids=lambda cls: cls.__name__)
    def test_a_class_in_the_contract_has_every_member(self, cls):
        """A member added to the protocol has to be added to all of these."""
        missing = sorted(m for m in _members(SpatialObject) if not hasattr(cls, m))
        assert not missing, f"{cls.__name__} is not a SpatialObject: {missing} missing"

    @pytest.mark.parametrize("cls", LEFT_OUT, ids=lambda cls: cls.__name__)
    def test_a_class_left_out_does_not_satisfy_it(self, cls):
        """One that has all the members belongs in the contract, and in its docstring."""
        missing = [m for m in _members(SpatialObject) if not hasattr(cls, m)]
        assert missing, (
            f"{cls.__name__} is a SpatialObject now: move it to the contract"
        )

    def test_the_docstring_names_the_same_classes(self):
        """A reader learns from the docstring who is in and who is not."""
        text = inspect.getdoc(SpatialObject)
        start = text.index("These classes are in the contract")
        listed = text[start : text.index("\n\n", start)]
        assert set(re.findall(r"[`.](\w+)`", listed)) == {
            cls.__name__ for cls in IN_THE_CONTRACT
        }
        left_out = re.findall(r"^- :class:`[\w.]+\.(\w+)`", text, flags=re.MULTILINE)
        assert left_out == [cls.__name__ for cls in LEFT_OUT]

    @pytest.mark.parametrize("protocol", [SpatialObject, LazySpatialObject])
    def test_the_docstring_lists_exactly_the_declared_members(self, protocol):
        """It listed `to_file`, which `SpatialObject` does not declare and `Dataset` lacks."""
        assert sorted(_documented(protocol)) == sorted(_members(protocol))


class TestToFileReferences:
    """A raster is written with `ds.io.to_file`, and `dataset/` sends no reader elsewhere."""

    def test_every_reference_in_dataset_resolves(self):
        """`Dataset` has no `to_file`, so a bare reference to it only works in a collection."""
        broken = []
        folder = Path(pyramids.dataset.__file__).parent
        for path in sorted(folder.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            plain = re.findall(r"(?<![\w.])(?:Dataset|ds)\.to_file\b", text)
            broken += [f"{path.name}: {mention}" for mention in plain]
            for target in re.findall(r":(?:meth|func):`~?([\w.]*\bto_file)`", text):
                owner, _, name = target.rpartition(".")
                if owner in ("", "DatasetCollection"):
                    found = path.name == "collection.py"
                else:
                    module, _, cls = owner.rpartition(".")
                    found = bool(module) and hasattr(
                        getattr(importlib.import_module(module), cls), name
                    )
                if not found:
                    broken.append(f"{path.name}: {target}")
        assert not broken, broken

    @pytest.mark.parametrize(
        "refused, error",
        [
            (lambda ds: ds.__reduce__(), TypeError),
            (
                lambda ds: ds.io.to_file("out.tif", compute=False),
                pickle.PicklingError,
            ),
        ],
        ids=["pickle", "delayed write"],
    )
    def test_the_error_of_an_in_memory_raster_names_a_method_it_has(
        self, ds, refused, error
    ):
        """Both refusals say how to save it first."""
        with pytest.raises(error) as raised:
            refused(ds)
        named = re.search(r"[Cc]all \.([\w.]+)\(path\)", str(raised.value)).group(1)
        owner = ds
        for part in named.split("."):
            owner = getattr(owner, part)
        assert callable(owner)
