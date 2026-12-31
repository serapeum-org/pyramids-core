"""Shared fixtures for UGRID tests.

Provides reusable mesh topologies, connectivity arrays, and
test file paths used across multiple test modules.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

try:
    # Imported once at module scope rather than inside the autouse fixture, which would run
    # the import machinery after every test in this package.
    from matplotlib import animation
    from matplotlib import pyplot as plt
except ImportError:  # pragma: no cover - matplotlib is a viz-extra dependency
    animation = None
    plt = None
_MATPLOTLIB_IMPORT = plt is not None

from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf.cf import write_attributes_to_md_array
from pyramids.netcdf.ugrid import _drivers
from pyramids.netcdf.ugrid._drivers import MESH_DRIVER_API_VERSION
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import (
    ACTIVE_MASK_ATTR,
    ACTIVE_MASK_ROLE,
    MeshTopologyInfo,
    MeshVariable,
)
from tests._driver_discovery_fixtures import make_register


def two_triangle_mesh() -> Mesh2d:
    """Return the shared 4-node / 2-face triangle mesh (shared across ugrid test modules)."""
    fnc = Connectivity(
        data=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.intp),
        fill_value=-1,
        cf_role="face_node_connectivity",
        original_start_index=0,
    )
    return Mesh2d(
        node_x=np.array([0.0, 1.0, 0.5, 1.5]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=fnc,
    )


def _square_mesh() -> Mesh2d:
    """Return the shared 5-node / 4-face square mesh."""
    fnc = Connectivity(
        data=np.array(
            [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            dtype=np.intp,
        ),
        fill_value=-1,
        cf_role="face_node_connectivity",
        original_start_index=0,
    )
    return Mesh2d(
        node_x=np.array([0.0, 1.0, 1.0, 0.0, 0.5]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0, 0.5]),
        face_node_connectivity=fnc,
    )


def make_two_triangle_ds(
    values: np.ndarray | None = None,
    var_name: str = "depth",
    nodata=None,
    global_attributes: dict | None = None,
    load_data: bool = True,
) -> MeshDataset:
    """Build a minimal 2-face triangular MeshDataset.

    Parameters ``nodata``, ``global_attributes``, and ``load_data``
    let callers test edge cases without rebuilding the mesh inline.
    """
    mesh = two_triangle_mesh()
    if load_data:
        if values is None:
            values = np.array([10.0, 20.0])
        kwargs: dict = dict(
            name=var_name,
            location="face",
            mesh_name="mesh2d",
            shape=values.shape,
            _data=values,
        )
    else:
        kwargs = dict(
            name=var_name,
            location="face",
            mesh_name="mesh2d",
            shape=(2,),
        )
    if nodata is not None:
        kwargs["nodata"] = nodata
    var = MeshVariable(**kwargs)
    return MeshDataset(
        mesh=mesh,
        data_variables={var_name: var},
        global_attributes=global_attributes or {},
    )


def make_square_ds(
    values: np.ndarray | None = None,
) -> MeshDataset:
    """Build a 4-face square MeshDataset with a center node."""
    mesh = _square_mesh()
    if values is None:
        values = np.array([1.0, 2.0, 3.0, 4.0])
    var = MeshVariable(
        name="elevation",
        location="face",
        mesh_name="mesh2d",
        shape=values.shape,
        _data=values,
    )
    return MeshDataset(
        mesh=mesh,
        data_variables={"elevation": var},
        global_attributes={},
    )


def make_single_triangle_ds(
    with_data: bool = False,
) -> MeshDataset:
    """Build a minimal 1-face triangular MeshDataset with no CRS."""
    fnc = Connectivity(
        data=np.array([[0, 1, 2]], dtype=np.intp),
        fill_value=-1,
        cf_role="face_node_connectivity",
        original_start_index=0,
    )
    mesh = Mesh2d(
        node_x=np.array([0.0, 1.0, 0.5]),
        node_y=np.array([0.0, 0.0, 1.0]),
        face_node_connectivity=fnc,
    )
    data_variables: dict[str, MeshVariable] = {}
    if with_data:
        data_variables["depth"] = MeshVariable(
            name="depth",
            location="face",
            mesh_name="mesh2d",
            shape=(1,),
            _data=np.array([5.0]),
        )
    return MeshDataset(
        mesh=mesh,
        data_variables=data_variables,
        global_attributes={},
    )


@pytest.fixture(scope="session")
def ugrid_convention_nc_path():
    """Path to the UGRID convention NC UGRID test file.

    Returns:
        Path: Absolute path to ugrid.nc.
    """
    return Path("tests/data/netcdf/ugrid/ugrid.nc")


@pytest.fixture
def triangle_mesh():
    """Minimal 2-face triangular mesh.

    Layout::

         2---3
        / \\ / \\
       0---1---4

    Returns:
        Mesh2d: 5 nodes, 2 triangular faces.
    """
    node_x = np.array([0.0, 1.0, 0.5, 1.5, 2.0])
    node_y = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    faces = np.array([[0, 1, 2], [1, 4, 3]], dtype=np.intp)
    return Mesh2d(
        node_x=node_x,
        node_y=node_y,
        face_node_connectivity=Connectivity(
            data=faces,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )


@pytest.fixture
def mixed_mesh():
    """3-face mixed mesh: 1 quad + 2 triangles.

    Layout::

       3---4---5
       |   |  /
       0---1-2

    Returns:
        Mesh2d: 6 nodes, 3 faces (1 quad, 2 triangles).
    """
    node_x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    node_y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    faces = np.array(
        [
            [0, 1, 4, 3],
            [1, 2, 5, -1],
            [1, 5, 4, -1],
        ],
        dtype=np.intp,
    )
    return Mesh2d(
        node_x=node_x,
        node_y=node_y,
        face_node_connectivity=Connectivity(
            data=faces,
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=0,
        ),
    )


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every matplotlib figure, and drop every animation, after each test here.

    The plot-marked tests build glyphs and animations, and matplotlib keeps both alive until
    they are released - which surfaced as `RuntimeWarning: More than 20 figures have been
    opened` from cleopatra, and as `Animation was deleted without rendering anything` landing
    on whichever unrelated test happened to be running when the collector got to it.

    `plt.close("all")` alone fixed only the first: a `FuncAnimation` is held by
    `Animation._all_anims`, so it outlives its figure and warns on collection. Clearing that
    list and collecting here means an animation a test discarded is accounted for inside that
    test.
    """
    yield
    if plt is None:  # pragma: no cover - matplotlib is a viz-extra dependency
        return
    pending = getattr(animation.Animation, "_all_anims", None)
    if pending:
        # Only when a test actually built one. Clearing the registry and collecting is what
        # stops the deletion warning landing on a later test, but doing it unconditionally
        # after every test in the package took the suite from ~35s to ~300s.
        pending.clear()
        gc.collect()
    plt.close("all")


class RecordingMeshDriver:
    """A fake mesh driver recording its ``can_open`` / ``read`` calls.

    Shared by the driver-dispatch tests for ``Mesh1d`` / ``Network`` / ``Mesh1d2d``
    ``read_file``: a subclass sets ``name`` and implements ``read`` (what the driver hands
    back), while the dispatch boilerplate -- the ``.nc`` suffix, the API version, the
    ``read_mesh`` capability, the call logs and ``can_open`` -- lives here once.
    """

    long_name = "recording mesh driver (fake)"
    suffixes = (".nc",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh"})

    def __init__(self) -> None:
        """Start with empty ``can_open`` / ``read`` call logs."""
        self.sniffed: list[str] = []
        self.read_calls: list[tuple[str, str | None]] = []

    def can_open(self, path: str) -> bool:
        """Claim any file offered, recording the path."""
        self.sniffed.append(path)
        return True


@pytest.fixture
def registered(monkeypatch):
    """Inject fake mesh drivers into the registry cache; returns the first instance.

    Returns a callable taking driver instances and returning the first one, so a test keeps a
    handle on the instance the registry hands to pyramids (shared helper).
    """
    return make_register(monkeypatch, _drivers)


@pytest.fixture
def netcdf_path(tmp_path):
    """An empty ``.nc`` file a fake driver claims.

    The driver claims every file it is offered, so the bytes never matter -- only that the
    path exists, since the existence check runs before any driver is consulted.
    """
    target = tmp_path / "mesh_driver_input_net.nc"
    target.write_bytes(b"")
    return target


def read_mdarray(path, name: str) -> np.ndarray:
    """Return a named MDArray's values from a written UGRID NetCDF file (shared test helper)."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    arr = ds.GetRootGroup().OpenMDArray(name)
    if arr is None:
        ds = None
        raise AssertionError(f"MDArray {name!r} not found in {path}")
    values = np.asarray(arr.ReadAsArray())
    ds = None
    return values


def read_string_mdarray(path, name: str) -> list[str]:
    """Return a named string MDArray's values as a list (shared test helper).

    String MDArrays are not readable via ``ReadAsArray`` (the SWIG bindings reject the string
    buffer type), so this reads them with ``MDArray.Read``, which returns a Python list.
    """
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    arr = ds.GetRootGroup().OpenMDArray(name)
    if arr is None:
        ds = None
        raise AssertionError(f"MDArray {name!r} not found in {path}")
    values = list(arr.Read())
    ds = None
    return values


def md_attrs(path, name: str) -> dict:
    """Return a named MDArray's attribute map from a written UGRID NetCDF file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    arr = ds.GetRootGroup().OpenMDArray(name)
    attrs = {} if arr is None else {a.GetName(): a.Read() for a in arr.GetAttributes()}
    ds = None
    return attrs


def mesh_topologies(path) -> dict:
    """Return ``{topology_var_name: topology_dimension}`` for every mesh_topology in the file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    rg = ds.GetRootGroup()
    out = {}
    for n in rg.GetMDArrayNames():
        arr = rg.OpenMDArray(n)
        attrs = {a.GetName(): a.Read() for a in arr.GetAttributes()}
        if attrs.get("cf_role") == "mesh_topology":
            td = attrs.get("topology_dimension")
            out[n] = None if td is None else int(td)
    ds = None
    return out


def mdarray_names(path) -> set:
    """Return the set of root-group MDArray names in a written UGRID NetCDF file."""
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    names = set(ds.GetRootGroup().GetMDArrayNames())
    ds = None
    return names


def make_square_row(
    values,
    *,
    epsg: int = 32631,
    location: str = "face",
    nodata: float | None = -9999.0,
    x0: float = 0.0,
    y0: float = 0.0,
    size: float = 1.0,
    n: int | None = None,
) -> MeshDataset:
    """A row of square faces holding `values` as `depth`: the mesh twin of a one-row raster.

    `values` may lead with a time axis. `n` is the number of squares, needed only when the
    variable is not on the faces.
    """
    array = np.asarray(values, dtype="float64")
    n = array.shape[-1] if n is None else n
    mesh = MeshDataset.from_arrays(
        node_x=np.tile(x0 + size * np.arange(n + 1.0), 2),
        node_y=np.repeat([y0, y0 + size], n + 1),
        face_node_connectivity=np.array(
            [[i, i + 1, i + n + 2, i + n + 1] for i in range(n)]
        ),
        data={"depth": array},
        data_locations={"depth": location},
        epsg=epsg,
    )
    mesh["depth"].nodata = nodata
    return mesh


def make_raster_row(
    values,
    *,
    epsg: int = 32631,
    nodata: float | None = -9999.0,
    x0: float = 0.0,
    size: float = 1.0,
) -> Dataset:
    """The one-row raster covering the same squares as `make_square_row`."""
    return Dataset.from_array(
        np.array([values], dtype="float64"),
        no_data_value=nodata,
        geo_ref=GeoReference(top_left_corner=(x0, size), cell_size=size, epsg=epsg),
    )


def make_square_grid(values, *, epsg: int = 32631, nodata=-9999.0) -> MeshDataset:
    """A block of unit square faces, one per cell of a 2-D array, row 0 on top as in a raster."""
    array = np.asarray(values)
    rows, cols = array.shape
    x, y = np.meshgrid(np.arange(cols + 1.0), np.arange(rows, -1.0, -1.0))
    corner = (np.arange(rows)[:, None] * (cols + 1) + np.arange(cols)).ravel()
    mesh = MeshDataset.from_arrays(
        node_x=x.ravel(),
        node_y=y.ravel(),
        face_node_connectivity=np.column_stack(
            [corner, corner + cols + 1, corner + cols + 2, corner + 1]
        ),
        data={"depth": array.ravel()},
        data_locations={"depth": "face"},
        epsg=epsg,
    )
    mesh["depth"].nodata = nodata
    return mesh


def make_raster_grid(values, *, epsg: int = 32631, nodata=-9999.0) -> Dataset:
    """The raster holding the same 2-D array as `make_square_grid`."""
    array = np.asarray(values)
    return Dataset.from_array(
        array,
        no_data_value=nodata,
        geo_ref=GeoReference(
            top_left_corner=(0.0, float(array.shape[0])), cell_size=1.0, epsg=epsg
        ),
    )


_SIX_QUADS = np.array([0, 1, 2, 4, 5, 6])[:, None] + np.array([0, 1, 5, 4])
FACES_LAST = ("time", "layer", "face")


def layered_values(steps: int, layers: int) -> np.ndarray:
    """A different number for each step, layer and face."""
    return np.arange(float(steps * layers * 6)).reshape(steps, layers, 6)


def write_layered_file(
    path,
    order,
    *,
    steps=2,
    layers=3,
    time_dim="time",
    face_dim="nmesh2d_face",
    centres=("face",),
    table=("face", "corner"),
    topology=(),
    central=True,
    mask=None,
):
    """A file of six quads in two rows, whose `sal` is stored along `order`.

    The dimension names are not the ones pyramids writes, so only the topology says which one
    holds the faces.

    Args:
        path: The file to write.
        order: The axes of `sal`, by the names in `FACES_LAST`.
        steps: The number of time steps.
        layers: The number of layers.
        time_dim: The name of the dimension that holds the time steps.
        face_dim: The name of the dimension that holds the faces.
        centres: The axes of the face centres, or `None` for a file without them.
        table: The axes of the face-node table.
        topology: More attributes for the topology variable.
        central: Write a topology variable. Without one the reader goes by `cf_role` and
            `standard_name`.
        mask: A wet/dry mask for `sal`, `(time, face)`. It is stored along `order`, less the layers.
    """
    xs, ys = np.meshgrid(np.arange(4.0), np.arange(3.0))
    names = {"time": time_dim, "layer": "nmesh2d_layer", "face": face_dim}
    ds = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    rg = ds.GetRootGroup()
    sizes = {"node": 12, "corner": 4, "face": 6, "time": steps, "layer": layers}
    dims = {
        key: rg.CreateDimension(names.get(key, f"nmesh2d_{key}"), None, None, size)
        for key, size in sizes.items()
    }

    def add(name, axes, values, attributes):
        kind = gdal.GDT_Int32 if values.dtype.kind == "i" else gdal.GDT_Float64
        array = rg.CreateMDArray(
            name, [dims[axis] for axis in axes], gdal.ExtendedDataType.Create(kind)
        )
        write_attributes_to_md_array(array, attributes)
        if axes:
            array.Write(np.ascontiguousarray(values))

    attributes = {
        "cf_role": "mesh_topology",
        "topology_dimension": 2,
        "node_coordinates": "node_x node_y",
        "face_node_connectivity": "face_nodes",
        **dict(topology),
    }
    add("node_x", ["node"], xs.ravel(), {"standard_name": "longitude"})
    add("node_y", ["node"], ys.ravel(), {"standard_name": "latitude"})
    corners = _SIX_QUADS.astype("int32")
    add(
        "face_nodes",
        table,
        corners if table[0] == "face" else corners.T,
        {"start_index": 0, "cf_role": "face_node_connectivity"},
    )
    if centres:
        attributes["face_coordinates"] = "face_x face_y"
        for name, values in (("face_x", xs), ("face_y", ys)):
            middle = values.ravel()[_SIX_QUADS].mean(axis=1)
            add(name, centres, np.broadcast_to(middle, [sizes[a] for a in centres]), {})
    if central:
        add("mesh2d", [], np.array(0, dtype="int32"), attributes)
    # On the faces and vertical, but no layer coordinate.
    on_faces = {} if central else {"location": "face"}
    add("bed", ["face"], np.zeros(6), {"standard_name": "altitude", **on_faces})
    if mask is not None:
        axes = [axis for axis in order if axis != "layer"]
        wet = np.asarray(mask, dtype="int32")
        add(
            "sal_active",
            axes,
            wet if axes == ["time", "face"] else wet.T,
            {ACTIVE_MASK_ATTR: ACTIVE_MASK_ROLE, "ancillary_for": "sal"},
        )
    stored = layered_values(steps, layers).transpose(
        [FACES_LAST.index(axis) for axis in order]
    )
    add("sal", order, stored, {"mesh": "mesh2d", "location": "face"})
