"""What `test_mesh_netcdf_api_parity.py` does not compare between a mesh and a NetCDF cube (#1923).

That guard holds the parameter names of the members both classes have. Three kinds of drift pass it:

* a method added to one side's engine only -- 49 had gathered before anyone listed them;
* one parameter with two defaults, so the same call does two things (`include_lowest` was `False`
  on a cube and `True` on a mesh, and `groupby_bins` binned differently);
* one member with two return types (`footprint` was a table on a raster and a bare shape on a mesh).

Each table below records what differs today and why. A new difference fails by name, and so does a
record that no longer holds.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest

from pyramids.netcdf import GeoReference, NetCDFBase
from pyramids.netcdf.engines import selection as cube_selection
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid import dataset as mesh_dataset
from pyramids.netcdf.ugrid.engines import selection as mesh_selection
from tests.guards.test_mesh_netcdf_api_parity import (
    CLASSIFICATION_TABLES,
    MESH,
    NETCDF,
    SHARED_ENGINES,
    _mesh_reaches,
    _public_members,
)

pytestmark = pytest.mark.core

#: `NetCDFBase` engine members the mesh offers under another name: `engine.member` -> the mesh's
#: `accessor.member`, and what the two have in common.
RENAMED_ON_MESH_ENGINE: dict[str, tuple[str, str]] = {
    "analysis.get_mask": ("analysis.notnull", "which elements hold a value"),
    "analysis.read_masks": (
        "topology.active_mask",
        "the stored mask itself; on a mesh that is the wet/dry one",
    ),
    "analysis.transect": (
        "analysis.sample_line",
        "a variable read along a line, with the distance along it",
    ),
    "glyph.histogram": ("glyph.plot_histogram", "the distribution, drawn"),
    "glyph.vector_field": ("glyph.plot_vector_field", "a pair of components, drawn"),
    "spatial.align": ("spatial.regrid", "this data on another object's cells"),
    "spatial.fill_gaps": (
        "analysis.fill_na_spatial",
        "each gap filled from the nearest value",
    ),
    "variables.add": ("variables.with_variable", "a mesh derives a new dataset"),
    "variables.remove": ("variables.drop_variables", "a mesh derives a new dataset"),
    "variables.rename": ("variables.rename_variable", "a mesh derives a new dataset"),
    "variables.set": ("variables.with_variable", "a mesh derives a new dataset"),
    "vector.to_polygons": ("vector.polygonize", "adjacent equal values merged"),
}

_TILES = "reads or writes the raster in pixel tiles; a mesh has no tiling"
_OVERVIEWS = "overviews are coarser copies of a pixel grid"
_HANDLE = "works on the GDAL handle or its bands, which a mesh does not expose"
_MAPPING = (
    "a dict method the cube refuses; the mesh's `variables` is a read-only mapping"
)

#: `NetCDFBase` engine members a mesh has no use for, each with the reason.
NETCDF_ENGINE_ONLY: dict[str, str] = {
    "analysis.create_mask_band": _HANDLE,
    "analysis.map_blocks": _TILES,
    "analysis.mask_flags": _HANDLE,
    "analysis.pan_sharpen": "fuses a coarse and a fine band of one satellite image",
    "glyph.set_color_ramp": "writes the colour table a raster band stores",
    "io.create_overviews": _OVERVIEWS,
    "io.get_block_arrangement": _TILES,
    "io.get_overview": _OVERVIEWS,
    "io.get_overview_dataset": _OVERVIEWS,
    "io.get_tile": _TILES,
    "io.overview_count": _OVERVIEWS,
    "io.read_overview_array": _OVERVIEWS,
    "io.read_windows": _TILES,
    "io.recreate_overviews": _OVERVIEWS,
    "io.stream_reduce": _TILES,
    "io.stream_transform": _TILES,
    "io.to_terrain_rgb": "encodes a grid of heights as web map tiles",
    "io.write_lock": _HANDLE,
    "io.write_target": _HANDLE,
    "terrain.to_terrain_rgb": "encodes a grid of heights as web map tiles",
    "variables.clear": _MAPPING,
    "variables.fromkeys": _MAPPING,
    "variables.pop": _MAPPING,
    "variables.popitem": _MAPPING,
    "variables.setdefault": _MAPPING,
    "vector.translate": "runs `gdal.Translate` on the handle, which a mesh does not expose",
}

#: Members only a mesh has, grouped by why a cube has none. Not work to be done on `NetCDFBase`;
#: listing them makes a new mesh member say which it is, or be built on both sides.
MESH_ONLY: dict[str, tuple[str, ...]] = {
    "the topology: elements, their numbers and their connections": (
        "boundary_node_strings",
        "groups",
        "mesh",
        "mesh_name",
        "mesh_names",
        "n_edge",
        "n_face",
        "n_node",
        "n_volume",
        "network",
        "topology",
        "volume_topology",
    ),
    "layers, a mesh axis with its own coordinate; a cube has named dimensions": (
        "collapse_layer",
        "isel_layer",
        "layer_coordinate",
        "layer_values",
        "n_layer",
        "n_layer_interface",
        "n_layer_interfaces",
        "n_layers",
        "sel_layer",
    ),
    "builds a mesh from something that holds a topology": (
        "combine_partitions",
        "from_arrays",
        "from_geodataframe",
        "from_mesh1d",
        "from_structured",
        "read_all",
    ),
    "crosses between a mesh and a raster, or between the parts of a mesh": (
        "burn",
        "rasterize_like",
        "regrid",
        "to_dataset",
        "to_location",
    ),
    "works on the faces and nodes themselves": (
        "laplace_interpolate",
        "plot_outline",
        "sample_random",
        "voronoi",
        "voronoi_polygons",
    ),
    "the mesh name of something a cube spells otherwise": (
        "attach_data",
        "convert_units",
        "coordinate_names",
        "crs_wkt",
        "drop_variables",
        "fill_na_spatial",
        "get_data",
        "interp_time",
        "masked_values",
        "polygonize",
        "rename_variable",
        "sample_line",
        "sel_time",
        "sel_time_range",
        "to_feature_collection",
        "with_variable",
    ),
    "one statistic over the one time axis: `reduce(how)` with the name for `how`": (
        "max",
        "mean",
        "min",
        "std",
        "sum",
        "var",
    ),
    "a deprecated alias on the mesh": (
        "clip_values",
        "data_variable_names",
        "time_values",
    ),
}

_NAMED_DIM = "a cube must be told which axis to run along; a mesh has one"

#: Parameters both sides take with another default: `where.member` -> each parameter's
#: `(NetCDFBase, MeshDataset)` pair, and why. `-` stands for no default: the argument is required.
DEFAULTS_DIFFER: dict[str, tuple[dict[str, tuple[str, str]], str]] = {
    "analysis.combine": (
        {"no_data_value": ("<derive>", "nan")},
        "a mesh marks a derived gap with NaN; a raster picks a marker its band type can hold",
    ),
    "analysis.domain_area": (
        {"unit": ("'m2'", "None")},
        "a mesh may carry no CRS, and the plain call has always answered in its own units",
    ),
    "analysis.get_histogram": (
        {"bins": ("6", "256")},
        "each side has shipped its own; changing either would change every plain call",
    ),
    "analysis.proximity": (
        {"distance_units": ("'GEO'", "'FACES'")},
        "a mesh has always counted faces, which needs no CRS",
    ),
    "analysis.sample": (
        {"points": ("-", "None")},
        "a mesh also takes `x` and `y`, so the table is optional",
    ),
    "analysis.where": (
        {"other": ("<derive>", "nan")},
        "a mesh marks a derived gap with NaN; a raster uses the band's own marker",
    ),
    "selection.bfill": ({"dim": ("-", "None")}, _NAMED_DIM),
    "selection.curvefit": (
        {"p0": ("-", "None")},
        "the mesh starts from ones when no first guess is given",
    ),
    "selection.dropna": ({"dim": ("-", "None")}, _NAMED_DIM),
    "selection.ffill": ({"dim": ("-", "None")}, _NAMED_DIM),
    "selection.interpolate_na": ({"dim": ("-", "None")}, _NAMED_DIM),
    "selection.rolling": ({"dim": ("-", "None")}, _NAMED_DIM),
    "vector.contour": (
        {"attribute": ("'elev'", "'level'")},
        "a mesh contours any quantity, and has always named the column `level`",
    ),
    "vector.to_geodataframe": (
        {
            "geometry": ("'point'", "None"),
            "location": ("'center'", "'face'"),
            "dropna": ("None", "False"),
        },
        "a cell has one place and a mesh has three, so `location` names faces, nodes or edges, "
        "each drawn as itself; rows stay lined up with the elements unless asked otherwise",
    ),
    "vector.trace_particles": (
        {"times": ("-", "None")},
        "a mesh variable carries its dates; a raster's bands do not",
    ),
}

_EAGER = "computed in memory; the lazy raster form comes with `chunks`"
_UNSAID = "one side declares no return type; there is nothing to compare"

#: Shared members that return something else, once each side's own dataset type counts as the same:
#: `where.member` -> `(NetCDFBase, MeshDataset)`, and why.
RETURNS_DIFFER: dict[str, tuple[str, str, str]] = {
    "analysis.apply": ("Self|None", "Self", "a raster can be changed in place"),
    "analysis.fill_domain": ("Self|None", "Self", "a raster can be changed in place"),
    "analysis.focal_apply": ("ndarray|Array", "ndarray", _EAGER),
    "analysis.focal_mean": ("ndarray|Array", "ndarray", _EAGER),
    "analysis.focal_std": ("ndarray|Array", "ndarray", _EAGER),
    "analysis.get_histogram": (
        "tuple[list,list[tuple[Any,Any]]]",
        "tuple[ndarray,ndarray]",
        "a raster answers GDAL's buckets as pairs; a mesh answers numpy's counts and edges",
    ),
    "analysis.proximity": (
        "Self",
        "ndarray",
        "a mesh answers the distances themselves, which belong to no variable",
    ),
    "analysis.sample": (
        "ndarray|SamplingDataset",
        "ndarray",
        "`extract_series` gives the series on a mesh",
    ),
    "analysis.zonal_stats": ("Any", "DataFrame", "a table on both; a cube says less"),
    "interop.to_dask_dataframe": ("", "Any", _UNSAID),
    "io.to_file": ("Any", "None", "a cube can defer the write and hand it back"),
    "io.to_stac_item": ("dict", "dict[str,Any]", "one type, spelled out on the mesh"),
    "io.to_xyz": (
        "DataFrame|None",
        "DataFrame",
        "a cube can write the table to a path instead",
    ),
    "io.to_zarr": ("", "Any", _UNSAID),
    "selection.cumulative": (
        "CumulativeAccessor",
        "MeshCumulativeAccessor",
        "parallel accessors over the same two reductions",
    ),
    "selection.weighted": (
        "Self",
        "float",
        "a mesh weights every face at one step down to one number; a cube keeps its other axes",
    ),
    "terrain.aspect": ("ndarray|Array", "ndarray", _EAGER),
    "terrain.hillshade": ("ndarray|Array", "ndarray", _EAGER),
    "terrain.slope": ("ndarray|Array", "ndarray", _EAGER),
    "variables.get": ("Self|Any", "Any", "a mesh inherits it from `Mapping`, untyped"),
    "variables.items": (
        "list[tuple[str,Self|LabeledArray]]",
        "",
        "a mesh inherits it from `Mapping`, untyped",
    ),
    "variables.keys": ("list[str]", "", "a mesh inherits it from `Mapping`, untyped"),
    "variables.values": (
        "list[Self|LabeledArray]",
        "",
        "a mesh inherits it from `Mapping`, untyped",
    ),
    "vector.cluster": (
        "tuple[ndarray,int,list,list]",
        "Self",
        "a mesh keeps the labels on their faces instead of listing the clusters",
    ),
    "flat.delete_global_attribute": ("", "Self", "a cube is edited, a mesh derived"),
    "flat.get": ("Any", "MeshVariable|Any", "each looks up its own variable type"),
    "flat.items": (
        "list[tuple[str,Self|LabeledArray]]",
        "list[tuple[str,MeshVariable]]",
        "each lists its own variable type",
    ),
    "flat.plot": ("ArrayGlyph", "Any", "each draws with its own cleopatra glyph"),
    "glyph.plot": ("ArrayGlyph", "Any", "each draws with its own cleopatra glyph"),
    "flat.refresh_metadata": (
        "NetCDFMetadata",
        "MeshMetadata",
        "parallel metadata models",
    ),
    "flat.set_global_attribute": ("", "Self", "a cube is edited, a mesh derived"),
    "flat.values": (
        "list[Self|LabeledArray]",
        "list[MeshVariable]",
        "each lists its own variable type",
    ),
}


@pytest.fixture(scope="module")
def sides() -> dict[str, tuple[type, type]]:
    """The two classes to compare at every place they share: each engine, and the flat surface."""
    cube, mesh = NetCDFBase.read_file(NETCDF), MeshDataset.read_file(MESH)
    pairs = {
        engine: (type(getattr(cube, engine)), type(getattr(mesh, engine)))
        for engine in SHARED_ENGINES
    }
    pairs["flat"] = (NetCDFBase, MeshDataset)
    return pairs


@pytest.fixture(scope="module")
def mesh() -> MeshDataset:
    """A mesh carrying variables."""
    return MeshDataset.read_file(MESH)


def _signature(owner: type, name: str) -> inspect.Signature | None:
    """A member's signature, or `None` for a property or anything that has none."""
    member = inspect.getattr_static(owner, name)
    member = getattr(member, "__func__", member)
    signature = None
    if not isinstance(member, property):
        try:
            signature = inspect.signature(member)
        except (TypeError, ValueError):
            pass
    return signature


def _shared_signatures(
    sides: dict[str, tuple[type, type]],
) -> dict[str, tuple[inspect.Signature, inspect.Signature]]:
    """Both signatures of every member the two sides share, by `where.member`."""
    found = {}
    for where, (cube, mesh) in sides.items():
        for name in sorted(_public_members(cube) & _public_members(mesh)):
            pair = _signature(cube, name), _signature(mesh, name)
            if None not in pair:
                found[f"{where}.{name}"] = pair
    return found


def _shown(default: object) -> str:
    """A default as the tables write it: its `repr`, or `-` for a required argument."""
    return "-" if default is inspect.Parameter.empty else repr(default)


def _differing_defaults(sides) -> dict[str, dict[str, tuple[str, str]]]:
    """The defaults that differ, for the parameters both sides of a member take."""
    differing = {}
    for where, (cube, mesh) in _shared_signatures(sides).items():
        pairs = {
            name: (_shown(cube.parameters[name].default), _shown(parameter.default))
            for name, parameter in mesh.parameters.items()
            if name in cube.parameters
        }
        pairs = {name: pair for name, pair in pairs.items() if pair[0] != pair[1]}
        if pairs:
            differing[where] = pairs
    return differing


def _returned(signature: inspect.Signature) -> str:
    """A return annotation with modules stripped and either side's own dataset as `Self`."""
    annotation = signature.return_annotation
    if annotation is inspect.Signature.empty:
        return ""
    text = re.sub(r"\b(?:[A-Za-z_]\w*\.)+", "", str(annotation)).replace(" ", "")
    text = text.replace("NDArray", "ndarray").replace(
        "FeatureCollection", "GeoDataFrame"
    )
    return re.sub(r"\b(?:NetCDFBase|NetCDF|Dataset|MeshDataset)\b", "Self", text)


def _differing_returns(sides) -> dict[str, tuple[str, str]]:
    """What the shared members return, where the two sides do not agree."""
    return {
        where: (_returned(cube), _returned(mesh))
        for where, (cube, mesh) in _shared_signatures(sides).items()
        if _returned(cube) != _returned(mesh)
    }


class TestNoEngineMemberIsOneSidedUnnoticed:
    """A method on one side's engine is on the other's, or its absence is a decision."""

    @staticmethod
    def _missing(sides, mesh) -> set[str]:
        """The cube's engine members a mesh has nowhere under their name, and not classified."""
        classified = {
            name for table in CLASSIFICATION_TABLES.values() for name in table
        }
        return {
            f"{engine}.{name}"
            for engine in SHARED_ENGINES
            for name in _public_members(sides[engine][0])
            if name not in classified and not _mesh_reaches(mesh, name)
        }

    def test_every_member_the_mesh_lacks_is_recorded(self, sides, mesh):
        """Add it to the mesh, or say where it is or why it has no use there."""
        recorded = set(RENAMED_ON_MESH_ENGINE) | set(NETCDF_ENGINE_ONLY)
        missing = self._missing(sides, mesh)
        assert not missing - recorded, (
            f"on a NetCDFBase engine and nowhere on a mesh: {sorted(missing - recorded)}. "
            "Build them there, or record them in RENAMED_ON_MESH_ENGINE or NETCDF_ENGINE_ONLY."
        )
        assert not recorded - missing, (
            f"recorded as missing, but on the mesh or gone from the cube: "
            f"{sorted(recorded - missing)}. Drop the entries."
        )
        assert not set(RENAMED_ON_MESH_ENGINE) & set(NETCDF_ENGINE_ONLY)

    @pytest.mark.parametrize("entry", sorted(RENAMED_ON_MESH_ENGINE))
    def test_the_other_name_exists(self, mesh, entry):
        """The mesh member a rename points at is really there.

        Args:
            mesh: A mesh carrying variables.
            entry: One renamed `engine.member`.
        """
        accessor, _, name = RENAMED_ON_MESH_ENGINE[entry][0].partition(".")
        assert hasattr(getattr(mesh, accessor), name), (
            f"{entry} is recorded as `mesh.{accessor}.{name}`, which does not exist"
        )

    def test_every_member_only_a_mesh_has_is_recorded(self, sides):
        """Build it on both sides, or say why a cube has none."""
        cube_names = set().union(*(_public_members(cube) for cube, _ in sides.values()))
        mesh_names = set().union(*(_public_members(mesh) for _, mesh in sides.values()))
        only = mesh_names - cube_names
        listed = [name for names in MESH_ONLY.values() for name in names]
        assert len(listed) == len(set(listed)), "a member is listed twice"
        assert not only - set(listed), (
            f"on a mesh and nowhere on NetCDFBase: {sorted(only - set(listed))}. Build them on "
            "both, or list them in MESH_ONLY under the reason."
        )
        assert not set(listed) - only, (
            f"listed as mesh-only, but shared or gone: {sorted(set(listed) - only)}"
        )


class TestTheSameCallMeansTheSameThing:
    """A parameter both sides take has one default, and a member one kind of answer."""

    def test_defaults(self, sides):
        """A default that differs, or a recorded one that changed, fails by name."""
        recorded = {where: pairs for where, (pairs, _) in DEFAULTS_DIFFER.items()}
        assert _differing_defaults(sides) == recorded, (
            "the defaults that differ are not the ones on record. Align them, or record the "
            "pair and the reason in DEFAULTS_DIFFER."
        )

    def test_return_types(self, sides):
        """A return type that differs, or a recorded one that changed, fails by name."""
        recorded = {
            where: (cube, mesh) for where, (cube, mesh, _) in RETURNS_DIFFER.items()
        }
        assert _differing_returns(sides) == recorded, (
            "the return types that differ are not the ones on record. Align them, or record "
            "the pair and the reason in RETURNS_DIFFER."
        )


#: The option lists each side declares for itself (#2037): the name, the cube's module and the
#: mesh's. They are kept apart because the two trees are, and equal because the API is one.
TWIN_OPTIONS = [
    ("_DIFF_LABELS", cube_selection, mesh_selection),
    ("_ROLLING_EXP_HOWS", cube_selection, mesh_selection),
]

#: The option lists the mesh takes from the cube (#2061). Its dataset module already imported
#: `_INTERP_MIN_POINTS`, the table keyed on `_INTERP_KINDS`, so a second copy kept nothing apart.
SHARED_OPTIONS = ["_BOUNDARIES", "_INTERP_KINDS"]


def _declared_at(module, name: str) -> str:
    """The `file:line` of a module's assignment to `name`."""
    lines = inspect.getsource(module).splitlines()
    number = next(n for n, line in enumerate(lines, 1) if line.startswith(f"{name} ="))
    return f"{module.__file__}:{number}"


class TestTheOptionListsAgree:
    """One argument takes the same values on a cube and on a mesh, and refuses in the same words."""

    @pytest.mark.parametrize("name, cube, mesh_side", TWIN_OPTIONS)
    def test_both_sides_list_the_same_options(self, name, cube, mesh_side):
        """An option added to one side only."""
        assert getattr(cube, name) == getattr(mesh_side, name), (
            f"{name} differs between {_declared_at(cube, name)} and "
            f"{_declared_at(mesh_side, name)}"
        )

    @pytest.mark.parametrize("name", SHARED_OPTIONS)
    def test_a_shared_list_is_not_declared_again(self, name):
        """Comparing values would pass for a copy, which can then drift."""
        assert getattr(mesh_dataset, name) is getattr(cube_selection, name), (
            f"{name} is declared again at {_declared_at(mesh_dataset, name)}. Import it from "
            "netcdf/engines/selection.py."
        )

    @pytest.mark.parametrize(
        "call",
        [
            lambda s, dim: s.coarsen(**dim, window=2, boundary="no_such"),
            lambda s, dim: s.diff(**dim, label="no_such"),
            lambda s, dim: s.rolling_exp(**dim, alpha=0.5, how="no_such"),
        ],
        ids=["boundary", "label", "how"],
    )
    def test_a_bad_option_is_refused_in_the_same_words(self, call):
        """The two listed the `rolling_exp` choices in different orders."""
        cube = NetCDFBase.from_array(
            np.ones((4, 2, 2)),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
            variable_name="t",
        )
        square = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            face_node_connectivity=np.array([[0, 1, 2, 3]]),
            data={"t": np.ones((4, 1))},
            data_locations={"t": "face"},
        )
        with pytest.raises(ValueError) as from_cube:
            call(cube.selection, {"dim": "time"})
        with pytest.raises(ValueError) as from_mesh:
            call(square.selection, {})
        assert str(from_mesh.value) == str(from_cube.value)

    def test_a_bad_interpolation_method_is_refused_in_the_same_words(self):
        """The message is the same but for the member it names, which each side has its own of."""
        ending = '() method must be one of {list(_INTERP_KINDS)}, got {method!r}."'
        for module in (cube_selection, mesh_dataset):
            assert ending in inspect.getsource(module), module.__name__


class TestTheCensusCatchesDrift:
    """Each sweep fails for the kind of change it is here for."""

    @pytest.mark.parametrize("side", [0, 1], ids=["cube", "mesh"])
    def test_a_method_added_to_one_side(self, sides, mesh, monkeypatch, side):
        """The case that let 49 members gather.

        Args:
            sides: The classes compared.
            mesh: A mesh carrying variables.
            monkeypatch: Takes the method off again.
            side: Which class gains it.
        """
        monkeypatch.setattr(
            sides["analysis"][side], "brand_new", lambda self: None, raising=False
        )
        census = TestNoEngineMemberIsOneSidedUnnoticed()
        check, given = (
            (census.test_every_member_the_mesh_lacks_is_recorded, (sides, mesh)),
            (census.test_every_member_only_a_mesh_has_is_recorded, (sides,)),
        )[side]
        with pytest.raises(AssertionError, match="brand_new"):
            check(*given)

    @pytest.mark.parametrize(
        "replacement",
        [
            lambda self, func, variable_name="other": None,
            lambda self, method="nearest": None,
        ],
        ids=["no-shared-default", "default"],
    )
    def test_a_default_changed_on_one_side(self, sides, monkeypatch, replacement):
        """`interp_like(method=)` agrees today; only a changed default is reported.

        Args:
            sides: The classes compared.
            monkeypatch: Restores the method.
            replacement: What `interp_like` becomes on the mesh.
        """
        monkeypatch.setattr(sides["selection"][1], "interp_like", replacement)
        changed = "method" in inspect.signature(replacement).parameters
        assert ("selection.interp_like" in _differing_defaults(sides)) == changed

    def test_a_return_type_changed_on_one_side(self, sides, monkeypatch):
        """`stats` answers a table on both; a bare number would be caught."""

        def stats(self) -> float: ...

        monkeypatch.setattr(sides["analysis"][1], "stats", stats)
        assert "analysis.stats" in _differing_returns(sides)
