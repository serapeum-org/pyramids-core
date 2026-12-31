"""Which classes have engines, and which engine members only call back into their class (#2058).

The rule is in `docs/adr/0008-engine-ownership.md`: an engine holds the implementation, and three
classes have no engines on purpose. What does not follow the rule yet is listed here by name. A new
case fails, and so does an entry that no longer holds.

The engines of `MeshDataset` are compared by `test_mesh_netcdf_api_parity.py` and
`test_mesh_netcdf_engine_census.py`, so only its engine base is checked here.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection, GeoReference
from pyramids.dataset.abstract_dataset import RasterBase
from pyramids.dataset.collection import _CollectionEngine
from pyramids.dataset.engines._base import _DatasetT, _Engine
from pyramids.feature import FeatureCollection
from pyramids.feature.series import SamplingDataset
from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.engines._on_a_store import ENGINES
from pyramids.netcdf.labeled import LabeledDataset
from pyramids.netcdf.ugrid.engines._base import _MeshEngine

pytestmark = pytest.mark.core

RECORD = Path(__file__).parents[2] / "docs" / "adr" / "0008-engine-ownership.md"

#: The accessors each class declares in its own body. `nc.variables` is a mapping of the variables,
#: and its operations are on the engine behind it, `_varops`.
ACCESSORS: dict[type, set[str]] = {
    Dataset: {
        "analysis",
        "bands",
        "cell",
        "cog",
        "georef",
        "glyph",
        "io",
        "spatial",
        "terrain",
        "vector",
    },
    NetCDFBase: {"_varops", "analysis", "glyph", "interop", "io", "selection"},
    DatasetCollection: {"analysis", "glyph", "io", "series", "spatial"},
}

#: Classes that have none, for the reasons in the record.
WITHOUT_ACCESSORS = (FeatureCollection, SamplingDataset, LabeledDataset)

#: Engine members that call the same operation on the class that owns the engine: `accessor.member`.
CALLS_BACK: dict[type, set[str]] = {
    Dataset: set(),
    NetCDFBase: set(),
    DatasetCollection: {
        "analysis.apply",
        "analysis.clip",
        "analysis.extract_series",
        "analysis.merge",
        "glyph.animate",
        "glyph.plot",
        "io.close",
        "io.to_file",
        "io.to_kerchunk",
        "io.to_netcdf",
        "io.to_zarr",
        "series.first",
        "series.groupby",
        "series.head",
        "series.iloc",
        "series.last",
        "series.max",
        "series.mean",
        "series.min",
        "series.reduce",
        "series.reduce_time",
        "series.resample",
        "series.std",
        "series.sum",
        "series.tail",
        "series.var",
        "spatial.align",
        "spatial.crop",
        "spatial.to_crs",
    },
}


def _class_body(cls: type) -> list[ast.stmt]:
    """The statements in the body of `cls`."""
    return ast.parse(textwrap.dedent(inspect.getsource(cls))).body[0].body


def _accessors(cls: type) -> dict[str, str]:
    """The accessors `cls` declares, each with the name of its engine class.

    An accessor is a property whose last line is `return SomeClass(self)`, whatever the class, or
    `return self._engine(SomeClass)`, which lets a whole NetCDF store have another one.
    """
    found = {}
    for node in _class_body(cls):
        built = getattr(node, "body", [None])[-1]
        call = built.value if isinstance(built, ast.Return) else None
        if not isinstance(call, ast.Call):
            continue
        given = [getattr(argument, "id", None) for argument in call.args]
        if ast.unparse(call.func) == "self._engine":
            engine = given[0]
        else:
            engine = getattr(call.func, "id", None) if given == ["self"] else None
        if isinstance(vars(cls).get(getattr(node, "name", "")), property) and re.match(
            "_?[A-Z]", engine or ""
        ):
            found[node.name] = engine
    return found


def _is_owner(node: ast.expr, names: set[str]) -> bool:
    """Whether an expression is the class that owns the engine: `self._ds`, a name for it, a cast."""
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "cast":
        node = node.args[1]
    is_attribute = (
        isinstance(node, ast.Attribute)
        and node.attr in ("_ds", "_dc")
        and isinstance(node.value, ast.Name)
    )
    return is_attribute or (isinstance(node, ast.Name) and node.id in names)


def _calls_itself_on_the_owner(method: ast.FunctionDef) -> bool:
    """Whether a method calls `<owner>.<its own name>`, with or without a leading underscore."""
    names = {
        target.id
        for node in ast.walk(method)
        if isinstance(node, ast.Assign) and _is_owner(node.value, set())
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in (method.name, f"_{method.name}")
        and _is_owner(node.func.value, names)
        for node in ast.walk(method)
    )


def _calling_back(cls: type) -> set[str]:
    """The public members of `cls`'s own engines that call themselves on `cls`."""
    found = set()
    module = inspect.getmodule(cls)
    for accessor, engine in _accessors(cls).items():
        found |= {
            f"{accessor}.{node.name}"
            for node in _class_body(getattr(module, engine))
            if isinstance(node, ast.FunctionDef)
            and not node.name.startswith("_")
            and _calls_itself_on_the_owner(node)
        }
    return found


@pytest.mark.parametrize("cls", ACCESSORS, ids=lambda cls: cls.__name__)
def test_the_accessors_are_the_recorded_ones(cls):
    """A new accessor is a decision about the class, so it shows up here."""
    assert set(_accessors(cls)) == ACCESSORS[cls]


@pytest.mark.parametrize("cls", WITHOUT_ACCESSORS, ids=lambda cls: cls.__name__)
def test_three_classes_have_no_accessor(cls):
    """Their operations are methods over functions. The record says when to look at that again."""
    assert _accessors(cls) == {}


@pytest.mark.parametrize("cls", CALLS_BACK, ids=lambda cls: cls.__name__)
def test_no_other_engine_member_calls_back_into_its_class(cls):
    """An engine owns its operation. Take an entry off the list when its code has moved."""
    assert _calling_back(cls) == CALLS_BACK[cls]


@pytest.mark.parametrize("engine", ENGINES.values(), ids=lambda cls: cls.__name__)
def test_the_engines_of_a_store_do_not_call_back_either(engine):
    """`nc.crop` calls an engine of the store, and not the other way round."""
    assert [
        node.name
        for node in _class_body(engine)
        if isinstance(node, ast.FunctionDef) and _calls_itself_on_the_owner(node)
    ] == []


def test_the_check_recognises_each_way_of_calling_back():
    """Direct, through a local name, through a cast, and to a private twin; a helper is fine."""
    source = """
    def crop(self): return self._ds.crop()
    def clip(self):
        owner = self._ds
        return cast("NetCDFBase", owner).clip()
    def read(self): return self._ds._read()
    def stats(self): return self._ds.analysis.stats() + self._ds.rows()
    """
    methods = ast.parse(textwrap.dedent(source)).body
    assert [_calls_itself_on_the_owner(method) for method in methods] == [
        True,
        True,
        True,
        False,
    ]


def test_the_engine_bases_are_three_with_one_contract():
    """One slot each, and only the raster one is bound to the raster base class."""
    assert _DatasetT.__bound__.__forward_arg__ == RasterBase.__name__
    assert not issubclass(DatasetCollection, RasterBase)
    slots = [base.__slots__ for base in (_Engine, _MeshEngine, _CollectionEngine)]
    assert slots == [("_ds",), ("_ds",), ("_dc",)]


def test_an_engine_keeps_a_temporary_dataset_alive():
    """The reference is a plain one, and the dataset holds no engine that would close a cycle."""
    dataset = Dataset.from_array(
        np.ones((2, 2), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
    )
    assert dataset.io._ds is dataset
    assert not any(isinstance(value, _Engine) for value in vars(dataset).values())


def test_the_record_names_every_class_and_this_guard():
    """The record and the tables above are one decision, written twice."""
    text = RECORD.read_text(encoding="utf-8")
    named = [cls.__name__ for cls in (*ACCESSORS, *WITHOUT_ACCESSORS)]
    assert [name for name in named if f"`{name}`" not in text] == []
    assert "tests/guards/test_engine_ownership.py" in text
