"""How `DatasetCollection` differs from `Dataset`, recorded so that it cannot drift unseen (#2065).

A collection is a stack of rasters, and the two share four accessors and a few plain members. Where a
name is on both it should be called the same way on both. Where it is not, the pair of parameter
lists is on record below with the reason, so a parameter added to one side fails by name until
somebody decides about the other.

Much of what is recorded is unfinished work and not a goal: apart from the analytics along time, the
engines of a collection only call the collection's own methods. The target is in
`docs/adr/0008-engine-ownership.md`. An entry that no longer holds fails too, so the lists shrink as
the code moves.

Not compared: what a raster has and a stack lacks. That is most of `Dataset`, and
`collection.apply` or a loop over `collection.datasets` reaches it.

The precedent is `test_mesh_netcdf_api_parity.py`, which does this for a mesh and a NetCDF cube.
"""

from __future__ import annotations

import inspect

import pytest

from pyramids.dataset import Dataset, DatasetCollection
from pyramids.dataset import collection as collection_module
from pyramids.dataset import dataset as dataset_module
from tests.guards.test_engine_ownership import _accessors
from tests.guards.test_mesh_netcdf_api_parity import (
    _forwards_everything,
    _parameters,
    _public_members,
)

pytestmark = pytest.mark.core

DATASET_ENGINES = {
    name: getattr(dataset_module, engine)
    for name, engine in _accessors(Dataset).items()
}
COLLECTION_ENGINES = {
    name: getattr(collection_module, engine)
    for name, engine in _accessors(DatasetCollection).items()
}

SHARED_ACCESSORS = {"analysis", "glyph", "io", "spatial"}
#: They work on the bands, cells or georeferencing of one raster, or make vectors of it.
DATASET_ONLY_ACCESSORS = {"bands", "cell", "cog", "georef", "terrain", "vector"}
#: A single raster has no time axis.
COLLECTION_ONLY_ACCESSORS = {"series"}

#: Members of a shared accessor that take other parameters on each side:
#: `accessor.member` -> (`Dataset`'s, `DatasetCollection`'s, why).
ENGINE_DIFFERENCES: dict[str, tuple[list[str], list[str], str]] = {
    "analysis.apply": (
        ["func", "band", "inplace", "elementwise"],
        ["ufunc", "inplace", "compute"],
        "vocabulary (`func`, `ufunc`); a stack applies to every band, and can defer",
    ),
    "analysis.clip": (
        ["min", "max", "bound_names"],
        ["min", "max", "inplace", "compute", "bound_names"],
        "a stack can be changed in place, and can defer",
    ),
    "analysis.extract_series": (
        ["features", "reducer", "name"],
        ["features", "reducer", "band", "name"],
        "a raster's bands are its series; a stack has a series of each band, so it asks which",
    ),
    "glyph.animate": (
        [
            "bands",
            "animation_axis_values",
            "exclude_value",
            "basemap",
            "interval",
            "fig",
            "ax",
            "backend",
            "kwargs",
        ],
        ["args", "kwargs"],
        "a stack's `animate` is its `plot` under another name; its frames are the timesteps",
    ),
    "glyph.plot": (
        [
            "band",
            "exclude_value",
            "overview",
            "overview_index",
            "basemap",
            "colorbar",
            "points",
            "kind",
            "title",
            "color",
            "contour",
            "cells",
            "data_style",
            "rgb_options",
            "backend",
            "fig",
            "ax",
            "kwargs",
        ],
        [
            "band",
            "exclude_value",
            "rgb_options",
            "basemap",
            "frame_label",
            "colorbar",
            "points",
            "color",
            "contour",
            "cells",
            "data_style",
            "animation_axis_values",
            "backend",
            "fig",
            "ax",
            "kwargs",
        ],
        "a stack is drawn as an animation, so it labels frames and has no overviews to choose",
    ),
    "io.to_file": (
        [
            "path",
            "band",
            "tile_length",
            "creation_options",
            "driver",
            "compute",
            "lock",
            "reopen",
        ],
        ["path", "driver", "band", "pattern", "name", "overwrite", "driver_options"],
        "a stack writes one file per timestep, so it names them; the order also differs",
    ),
    "io.to_zarr": (
        ["store", "chunks", "kwargs"],
        [
            "store",
            "compute",
            "mode",
            "storage_options",
            "compressor",
            "append_dim",
            "region",
        ],
        "a stack can append along time; a raster passes its options on undeclared",
    ),
    "spatial.align": (
        ["alignment_src", "method"],
        ["alignment_src", "inplace", "method", "compute"],
        "a stack can be changed in place, and can defer; `method` is third there",
    ),
    "spatial.crop": (
        ["mask", "touch", "bbox", "epsg", "all_touched"],
        ["mask", "inplace", "touch", "bbox", "epsg", "all_touched", "compute"],
        "a stack can be changed in place, and can defer; `touch` is third there",
    ),
    "spatial.to_crs": (
        [
            "crs",
            "method",
            "maintain_alignment",
            "cell_size",
            "bbox",
            "multithread",
            "to_epsg",
        ],
        ["to_epsg", "method", "maintain_alignment", "inplace", "compute"],
        "vocabulary: `to_epsg` is the deprecated name of `crs` on a raster; the output grid "
        "cannot be chosen for a stack",
    ),
}

#: Members of a shared accessor that only a collection has.
COLLECTION_ONLY_MEMBERS: dict[str, str] = {
    "analysis.merge": "one mosaic of all the timesteps; for rasters it is `merge_rasters`",
    "io.close": "`Dataset.close` is a method of the class",
    "io.to_kerchunk": "references the files of a stack as one store",
    "io.to_netcdf": "writes the time axis; a raster is written with `to_file`",
}

#: Plain members on both classes that take other parameters: member -> (`Dataset`'s, the
#: collection's, why). `plot` and `animate` are the accessor's, above.
FLAT_DIFFERENCES: dict[str, tuple[list[str], list[str], str]] = {
    "from_archive": (
        [
            "url_or_path",
            "kind",
            "member_glob",
            "band_names",
            "align",
            "no_data_value",
            "path",
        ],
        ["url_or_path", "kind", "member_glob", "meta", "open_options", "validate"],
        "the members of the archive become the bands of a raster, or the timesteps of a stack",
    ),
    "from_zarr": (
        ["store", "chunks", "storage_options", "level", "data_name"],
        ["store", "storage_options"],
        "a raster can be read lazily, at an overview level or from a named array",
    ),
}

#: Methods of a collection that no accessor offers. A new one goes on an engine, so this stays empty.
WITHOUT_ACCESSOR: set[str] = set()

#: A name that means one thing on a raster and another on a stack.
COLLISIONS = {
    "resample": "`spatial.resample` changes the cell size; `series.resample` bins time",
}


def _collection_parameters(accessor: str, member: str) -> list[str]:
    """What a member of a collection's engine takes.

    The engines take `*args, **kwargs` and pass them to the collection's method of the same name, so
    the parameters are read there until the engine has its own.
    """
    parameters = _parameters(COLLECTION_ENGINES[accessor], member)
    if _forwards_everything(parameters):
        parameters = _parameters(DatasetCollection, member)
    return parameters


def _pairs(measured: dict) -> dict:
    """A table of differences without the reasons, to compare with what is measured."""
    return {name: tuple(entry[:2]) for name, entry in measured.items()}


def test_the_accessors_are_shared_as_recorded():
    """Which ones both have, and which only one of them."""
    ours, theirs = set(DATASET_ENGINES), set(COLLECTION_ENGINES)
    assert ours & theirs == SHARED_ACCESSORS
    assert ours - theirs == DATASET_ONLY_ACCESSORS
    assert theirs - ours == COLLECTION_ONLY_ACCESSORS


def test_shared_engine_members_differ_only_as_recorded():
    """A parameter added to one side, or an entry that has been aligned, shows up by name."""
    measured = {}
    for accessor in SHARED_ACCESSORS:
        engine = DATASET_ENGINES[accessor]
        for member in _public_members(engine) & _public_members(
            COLLECTION_ENGINES[accessor]
        ):
            pair = (
                _parameters(engine, member),
                _collection_parameters(accessor, member),
            )
            if pair[0] != pair[1]:
                measured[f"{accessor}.{member}"] = pair
    assert measured == _pairs(ENGINE_DIFFERENCES)


def test_members_only_a_collection_has_are_the_recorded_ones():
    """On an accessor both share, a stack-only member needs a reason."""
    measured = {
        f"{accessor}.{member}"
        for accessor in SHARED_ACCESSORS
        for member in _public_members(COLLECTION_ENGINES[accessor])
        - _public_members(DATASET_ENGINES[accessor])
    }
    assert measured == set(COLLECTION_ONLY_MEMBERS)


def test_shared_plain_members_differ_only_as_recorded():
    """The same for the methods on the classes themselves."""
    measured = {}
    shared = _public_members(Dataset) & _public_members(DatasetCollection)
    for member in shared - {"animate", "plot"}:
        pair = _parameters(Dataset, member), _parameters(DatasetCollection, member)
        if pair[0] != pair[1]:
            measured[member] = pair
    assert measured == _pairs(FLAT_DIFFERENCES)


def test_every_method_of_a_collection_has_an_accessor_except_the_recorded_ones():
    """A new stack-wide method goes on an engine."""
    methods = {
        name
        for name in _public_members(DatasetCollection)
        if inspect.isfunction(inspect.getattr_static(DatasetCollection, name))
    }
    offered = set().union(*map(_public_members, COLLECTION_ENGINES.values()))
    assert methods - offered == WITHOUT_ACCESSOR


def test_an_engine_that_owns_a_method_takes_what_the_collection_takes():
    """Both spellings of one operation: the same parameters, defaults and annotations (#2087)."""
    owned = {
        name: str(inspect.signature(getattr(engine, name)))
        for engine in COLLECTION_ENGINES.values()
        for name in _public_members(engine)
        if not _forwards_everything(_parameters(engine, name))
    }
    on_the_class = {
        name: str(inspect.signature(getattr(DatasetCollection, name))) for name in owned
    }
    assert owned
    assert owned == on_the_class


def test_a_name_is_on_the_same_accessor_on_both():
    """`collection.spatial.crop` is where `dataset.spatial.crop` is, except for the collisions."""
    on_any = set().union(*map(_public_members, DATASET_ENGINES.values()))
    elsewhere = {
        member
        for accessor, engine in COLLECTION_ENGINES.items()
        for member in _public_members(engine) & on_any
        if member not in _public_members(DATASET_ENGINES.get(accessor, object))
    }
    assert elsewhere == set(COLLISIONS)
