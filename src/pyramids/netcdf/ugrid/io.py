"""UGRID topology detection and NetCDFBase I/O.

Handles reading UGRID mesh topology from NetCDF files using the
GDAL MDIM API, and writing UGRID-compliant NetCDF files.

Depends on:
    - cf.py: grid_mapping_to_srs() for CRS reconstruction
    - utils.py: _read_attributes() for reading GDAL attributes
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from osgeo import gdal

if TYPE_CHECKING:
    from pyramids.netcdf.ugrid.branches import Network
    from pyramids.netcdf.ugrid.mesh1d import Mesh1d
    from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
    from pyramids.netcdf.ugrid.mesh3d import Mesh3d

from pyramids.base.crs import sr_from_epsg
from pyramids.netcdf._mdim import open_mdarray, read_unpacked
from pyramids.netcdf.cf import (
    build_coordinate_attrs,
    grid_mapping_to_srs,
    grid_mapping_var_attrs,
    is_mesh_topology,
    srs_from_wkt,
    write_attributes_to_md_array,
)
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import (
    ACTIVE_MASK_ATTR,
    ACTIVE_MASK_PARENT_ATTR,
    ACTIVE_MASK_ROLE,
    ACTIVE_MASK_SUFFIX,
    DEFAULT_MESH1D_NAME,
    DEFAULT_MESH3D_NAME,
    DEFAULT_MESH_NAME,
    LAYER_COORDINATE_STANDARD_NAMES,
    PYRAMIDS_ROLE_ATTR,
    VOLUME_ROLE_INTERFACE_Z,
    VOLUME_ROLE_LAYER_COUNT,
    VOLUME_ROLE_LAYER_Z,
    VOLUME_ROLE_VOLUME_OFFSET,
    BoundaryNodeString,
    LayerCoordinate,
    MeshGroup,
    MeshTopologyInfo,
    MeshVariable,
    VolumeTopology,
    _names_time,
)
from pyramids.netcdf.utils import _read_attributes


class _MeshArrayScan:
    """A one-pass scan of a root group's MDArrays for UGRID topology detection.

    Opening an MDArray and reading its attributes is the inner-loop cost of topology
    detection, and the old code paid it 5–6× by re-opening every array in each
    ``_find_*`` / ``_detect_*`` / ``_collect_*`` / ``_lonlat_*`` helper. This scans the
    group **once** up front — caching each opened array, its attributes, and its
    dimension names — and the helpers read from the cache instead of re-opening.

    Attributes:
        rg: The root group (kept for opening names not in the initial listing, e.g.
            externally-referenced meshes or scalar CRS variables GDAL filters out).
        names: The MDArray names that opened successfully, in listing order.
        attrs: ``{name: attribute dict}``.
        dims: ``{name: [dimension name, ...]}``.
    """

    def __init__(self, rg: gdal.Group):
        self.rg = rg
        self._arrays: dict[str, gdal.MDArray] = {}
        self.attrs: dict[str, dict] = {}
        self.dims: dict[str, list[str]] = {}
        for name in rg.GetMDArrayNames() or []:
            arr = open_mdarray(rg, name)
            if arr is None:
                continue
            self._arrays[name] = arr
            self.attrs[name] = _read_attributes(arr)
            self.dims[name] = [d.GetName() for d in arr.GetDimensions()]

    @property
    def names(self) -> list[str]:
        """Names of the arrays captured by the scan, in listing order."""
        return list(self._arrays)

    @property
    def hidden(self) -> list[str]:
        """Names GDAL leaves out of its listing, in file order: a scalar, such as a topology variable.

        A scalar that shares its name with a dimension is not among them. It is no topology, and
        opening one makes GDAL fail with an HDF error on every later read of the file, as ADCIRC
        output shows.
        """
        listed = self.rg.GetMDArrayNames(["SHOW_ALL=YES"]) or []
        dimensions = {dim.GetName() for dim in self.rg.GetDimensions() or []}
        return [
            name
            for name in listed
            if name not in self._arrays and name not in dimensions
        ]

    def open(self, name: str) -> gdal.MDArray | None:
        """Return a scanned array, falling back to a guarded open for names off the list."""
        arr = self._arrays.get(name)
        return arr if arr is not None else open_mdarray(self.rg, name)

    def attrs_of(self, name: str) -> dict:
        """Attributes of ``name`` from the scan, or a fresh read for off-list names."""
        if name in self.attrs:
            return self.attrs[name]
        arr = self.open(name)
        return _read_attributes(arr) if arr is not None else {}


def _split_coord_pair(attrs: dict, key: str) -> tuple[str | None, str | None]:
    """Split a UGRID ``"<x> <y>"`` coordinate-list attribute into its two variable names.

    UGRID stores node/face/edge coordinate references as a space-separated pair in a
    single attribute (e.g. ``node_coordinates = "mesh_node_lon mesh_node_lat"``). Returns
    ``(None, None)`` when the attribute is missing or not a string, and pads with ``None``
    when only one name is present.
    """
    value = attrs.get(key, "")
    parts = value.split() if isinstance(value, str) else []
    x = parts[0] if len(parts) > 0 else None
    y = parts[1] if len(parts) > 1 else None
    return x, y


#: How CF marks a coordinate variable as the x or the y one: its `axis`, or one of these standard names.
_XY_STANDARD_NAMES = {
    "X": ("projection_x_coordinate", "longitude", "grid_longitude"),
    "Y": ("projection_y_coordinate", "latitude", "grid_latitude"),
}


def _network_coord_pair(
    scan: _MeshArrayScan, attrs: dict, key: str
) -> tuple[str | None, str | None]:
    """The x and the y among the coordinates a 1D topology lists, or `(None, None)`.

    A mesh that lies along a branch layer may list the branch number and the offset of each node
    before x and y, or instead of them, as D-Flow FM does. The first two names are then no
    position, so x and y are told by their CF attributes. Without those, the first two names are
    taken only if the mesh names no branch layer (`coordinate_space`).

    Args:
        scan: One-pass scan of the root group's arrays and their attributes.
        attrs: The attributes of the topology variable.
        key: `"node_coordinates"` or `"edge_coordinates"`.

    Returns:
        tuple: The two variable names, or `(None, None)` when the file gives no x and y.
    """
    found: dict[str, str] = {}
    listed = attrs.get(key)
    for name in listed.split() if isinstance(listed, str) else []:
        own = scan.attrs_of(name)
        for axis, standard_names in _XY_STANDARD_NAMES.items():
            if own.get("axis") == axis or own.get("standard_name") in standard_names:
                found.setdefault(axis, name)
    pair: tuple[str | None, str | None] = found.get("X"), found.get("Y")
    if None in pair:
        placed = "coordinate_space" in attrs
        pair = (None, None) if placed else _split_coord_pair(attrs, key)
    return pair


def parse_ugrid_topology(rg: gdal.Group) -> list[MeshTopologyInfo]:
    """Detect and parse all UGRID mesh topologies from a GDAL root group.

    Detection strategy (handles diverse real-world files):

    1. Primary: Scan all MDArrays for `cf_role = "mesh_topology"` attribute.
    2. Fallback: Scan for variables with `topology_dimension` AND
       `node_coordinates` attributes (older files without cf_role).
    3. Scalar check: GDAL may filter 0-dimensional arrays from
       `GetMDArrayNames()`. Explicitly try `OpenMDArray(name)` for
       variable names found in other variables' `mesh` attributes, and
       for 1D topologies that no variable names.

    Args:
        rg: GDAL root group from a multidimensional NetCDF file.

    Returns:
        List of MeshTopologyInfo, one per mesh found in the file.
        Most files have exactly one mesh. Empty list if no UGRID topology.
        The order is that of the file, except that a 1D topology found only
        because it is one comes last.
    """
    topologies: list[MeshTopologyInfo] = []
    scan = _MeshArrayScan(rg)

    for name, md_arr in _find_mesh_topology_arrays(scan).items():
        topo = _parse_single_topology(scan, name, md_arr)
        if topo is not None:
            topologies.append(topo)

    # Fallback: UGRID-style files declare topology purely via cf_role on the connectivity variable
    # (no central mesh_topology variable). Infer a face/node mesh from it (#589).
    if not topologies:
        inferred = _infer_topology_from_connectivity(scan)
        if inferred is not None:
            topologies.append(inferred)

    return [
        replace(topo, element_dimensions=_element_dimensions(rg, topo))
        for topo in topologies
    ]


def _find_mesh_topology_arrays(scan: _MeshArrayScan) -> dict[str, gdal.MDArray]:
    """Mesh-topology variables mapped to their (already-opened) MDArrays.

    Includes variables tagged `cf_role=mesh_topology` or carrying the `topology_dimension` +
    `node_coordinates` pair, plus externally-referenced meshes. Returning the opened arrays lets
    the caller parse them without re-opening each one.

    GDAL does not list a scalar topology variable, so one is found through the variables that name
    it in their `mesh` attribute. A 1D file may have none: a D-Flow FM network file holds a mesh and
    no results. A 1D topology is therefore looked up by itself as well, after the others.
    """
    mesh_arrays: dict[str, gdal.MDArray] = {}
    # A dict for its order: with a set, the first mesh of a file changed from one run to the next.
    referenced_meshes: dict[str, None] = {}
    scanned_names = scan.names
    for name in scanned_names:
        attrs = scan.attrs[name]
        if is_mesh_topology(attrs):
            mesh_arrays[name] = scan.open(name)
        mesh_ref = attrs.get("mesh")
        if isinstance(mesh_ref, str) and mesh_ref not in scanned_names:
            referenced_meshes[mesh_ref] = None

    mesh_arrays.update(_hidden_topology_arrays(scan, referenced_meshes))
    return mesh_arrays


def _hidden_topology_arrays(
    scan: _MeshArrayScan, referenced: dict[str, None]
) -> dict[str, gdal.MDArray]:
    """The topology variables GDAL does not list, mapped to their opened arrays.

    Args:
        scan: One-pass scan of the root group's arrays and their attributes.
        referenced: The names that variables give in their `mesh` attribute, in order.

    Returns:
        dict: First the referenced ones, in file order, then every other 1D topology.
    """
    found: dict[str, gdal.MDArray] = {}
    hidden = scan.hidden
    in_file_order = [name for name in hidden if name in referenced]
    for name in dict.fromkeys([*in_file_order, *referenced]):
        md_arr = scan.open(name)
        if md_arr is not None and "node_coordinates" in _read_attributes(md_arr):
            found[name] = md_arr
    for name in hidden:
        attrs = {} if name in found else scan.attrs_of(name)
        if is_mesh_topology(attrs) and attrs.get("topology_dimension") == 1:
            found[name] = scan.open(name)
    return found


def _find_array_by_cf_role(scan: _MeshArrayScan, role: str) -> str | None:
    """Name of the first array whose ``cf_role`` attribute equals ``role`` (or None)."""
    for name in scan.names:
        if scan.attrs[name].get("cf_role") == role:
            return name
    return None


def _lonlat_coord_vars(
    scan: _MeshArrayScan, face_dim: str, *, on_face: bool
) -> tuple[str | None, str | None]:
    """The 1-D longitude/latitude coordinate variables on the face dim (``on_face``) or node dim."""
    x_var = y_var = None
    for name in scan.names:
        dims = scan.dims[name]
        if len(dims) != 1 or (dims[0] == face_dim) != on_face:
            continue
        standard_name = scan.attrs[name].get("standard_name")
        if standard_name == "longitude":
            x_var = name
        elif standard_name == "latitude":
            y_var = name
    return x_var, y_var


def _collect_mesh_data_variables(scan: _MeshArrayScan) -> dict[str, str]:
    """Map each variable carrying a ``location`` attribute to that location (node/edge/face)."""
    data_variables: dict[str, str] = {}
    for name in scan.names:
        location = scan.attrs[name].get("location")
        if isinstance(location, str):
            data_variables[name] = location
    return data_variables


def _detect_face_dim(scan: _MeshArrayScan, conn_dims: list[str]) -> str:
    """Which of the connectivity's two dims is the face dimension.

    The UGRID spec permits either ``(face, node)`` or ``(node, face)`` storage for
    ``face_node_connectivity``, so the order can't be assumed. A variable that lives **on faces** —
    a face coordinate variable (``standard_name`` longitude/latitude) or a ``location=face`` data
    variable — is 1-D on the face dimension, so its dimension identifies which connectivity dim is
    the face dim. Falls back to the first connectivity dim (the common ``(face, node)`` order) when no
    such signal exists. Node-located 1-D variables are on the node dim, which is not a connectivity
    dim, so they are naturally ignored by the ``in conn_dims`` check.
    """
    result = conn_dims[0]
    for name in scan.names:
        attrs = scan.attrs[name]
        on_face = attrs.get("location") == "face" or attrs.get("standard_name") in (
            "longitude",
            "latitude",
        )
        dims = scan.dims[name]
        if on_face and len(dims) == 1 and dims[0] in conn_dims:
            result = dims[0]
            break
    return result


def _infer_topology_from_connectivity(scan: _MeshArrayScan) -> MeshTopologyInfo | None:
    """Infer a 2-D face/node mesh when no central ``mesh_topology`` variable exists.

    Used for UGRID files (e.g. UGRID meshes) that mark roles with ``cf_role`` on the connectivity
    variable rather than on a dummy topology variable. ``face_node_connectivity`` is 2-D
    ``(face, max_nodes_per_face)``; the face dimension is detected via :func:`_detect_face_dim` (a
    face-located data variable or face coordinate variable shares the face dimension), falling back to
    the connectivity's **first** dimension — the standard UGRID ``(face, node)`` order — when no such
    signal exists. Node and face coordinate variables are then matched by ``standard_name``
    (``longitude``/``latitude``) on the node vs. face dimension.
    """
    conn_name = _find_array_by_cf_role(scan, "face_node_connectivity")
    if conn_name is None:
        return None

    conn_dims = scan.dims[conn_name]
    if len(conn_dims) != 2:
        return None
    face_dim = _detect_face_dim(scan, conn_dims)

    node_x_var, node_y_var = _lonlat_coord_vars(scan, face_dim, on_face=False)
    if node_x_var is None or node_y_var is None:
        return None
    face_x_var, face_y_var = _lonlat_coord_vars(scan, face_dim, on_face=True)

    return MeshTopologyInfo(
        mesh_name=DEFAULT_MESH_NAME,
        topology_dimension=2,
        node_x_var=node_x_var,
        node_y_var=node_y_var,
        face_node_var=conn_name,
        edge_node_var=None,
        face_edge_var=None,
        face_face_var=None,
        edge_face_var=None,
        boundary_node_var=None,
        face_x_var=face_x_var,
        face_y_var=face_y_var,
        edge_x_var=None,
        edge_y_var=None,
        data_variables=_collect_mesh_data_variables(scan),
        crs_wkt=_detect_crs(scan, node_x_var),
        element_dimensions={"face": face_dim},
    )


def _parse_single_topology(
    scan: _MeshArrayScan,
    mesh_name: str,
    md_arr: gdal.MDArray,
) -> MeshTopologyInfo | None:
    """Parse a single mesh topology variable into MeshTopologyInfo.

    Reads all UGRID-standard attributes from the topology variable
    and scans all other variables in the root group for data variables
    that reference this mesh.

    Args:
        scan: One-pass scan of the root group's arrays and their attributes.
        mesh_name: Name of the topology variable.
        md_arr: The topology MDArray.

    Returns:
        MeshTopologyInfo or None if the variable lacks required attributes.
    """
    result = None
    attrs = _read_attributes(md_arr)
    topo_dim = attrs.get("topology_dimension")

    node_x_var, node_y_var = _split_coord_pair(attrs, "node_coordinates")

    if topo_dim is not None and node_x_var is not None and node_y_var is not None:
        topo_dim = int(cast("int", topo_dim))

        # UGRID connectivity attributes are CF variable-name strings; the
        # generic attrs map types values as the broad GDAL value union.
        face_node_var = cast(str | None, attrs.get("face_node_connectivity"))
        edge_node_var = cast(str | None, attrs.get("edge_node_connectivity"))
        face_edge_var = cast(str | None, attrs.get("face_edge_connectivity"))
        face_face_var = cast(str | None, attrs.get("face_face_connectivity"))
        edge_face_var = cast(str | None, attrs.get("edge_face_connectivity"))
        boundary_node_var = cast(str | None, attrs.get("boundary_node_connectivity"))

        face_x_var, face_y_var = _split_coord_pair(attrs, "face_coordinates")
        edge_x_var, edge_y_var = _split_coord_pair(attrs, "edge_coordinates")
        if topo_dim == 1:
            node_x, node_y = _network_coord_pair(scan, attrs, "node_coordinates")
            # Empty rather than dropped: the reader can then say what this mesh lacks.
            node_x_var, node_y_var = node_x or "", node_y or ""
            edge_x_var, edge_y_var = _network_coord_pair(
                scan, attrs, "edge_coordinates"
            )

        data_variables: dict[str, str] = {}
        for var_name in scan.names:
            var_attrs = scan.attrs[var_name]
            if var_attrs.get("mesh") == mesh_name:
                location = var_attrs.get("location", "unknown")
                if isinstance(location, str):
                    data_variables[var_name] = location

        crs_wkt = _detect_crs(scan, node_x_var)

        result = MeshTopologyInfo(
            mesh_name=mesh_name,
            topology_dimension=topo_dim,
            node_x_var=node_x_var,
            node_y_var=node_y_var,
            face_node_var=face_node_var,
            edge_node_var=edge_node_var,
            face_edge_var=face_edge_var,
            face_face_var=face_face_var,
            edge_face_var=edge_face_var,
            boundary_node_var=boundary_node_var,
            face_x_var=face_x_var,
            face_y_var=face_y_var,
            edge_x_var=edge_x_var,
            edge_y_var=edge_y_var,
            data_variables=data_variables,
            crs_wkt=crs_wkt,
            coordinate_space=cast(str | None, attrs.get("coordinate_space")),
        )

    return result


def _crs_wkt_from_grid_mapping_attrs(
    crs_attrs: Mapping[str, Any],
) -> tuple[bool, str | None]:
    """Resolve a CRS WKT from a candidate CRS / grid-mapping variable's attributes.

    Returns `(matched, wkt)`. `matched` is `True` when the variable carries a CRS
    signal (a `crs_wkt` / `spatial_ref` WKT string, or a `grid_mapping_name`) — in
    which case the search stops even if the grid-mapping conversion fails and `wkt` is
    `None`. `matched` is `False` when the variable has no CRS signal, so the caller
    should keep scanning further candidates.

    Where the name is no projection, the `epsg` attribute is used. D-Flow FM gives its projected
    CRS that way, beside the name "Unknown projected", and not always a WKT as well.

    Args:
        crs_attrs: Attributes of a candidate CRS / grid-mapping variable.

    Returns:
        tuple: `(matched, wkt)` as described above.
    """
    wkt = crs_attrs.get("crs_wkt") or crs_attrs.get("spatial_ref")
    if isinstance(wkt, str):
        return True, wkt
    gmn = crs_attrs.get("grid_mapping_name")
    if isinstance(gmn, str):
        try:
            return True, grid_mapping_to_srs(gmn, dict(crs_attrs)).ExportToWkt()
        except (ValueError, RuntimeError):
            return True, _wkt_of_code(crs_attrs.get("epsg"))
    return False, None


def _wkt_of_code(code: Any) -> str | None:
    """The WKT of an EPSG code from a file, or `None` for no code, for 0 and for an unknown one."""
    result = None
    with suppress(ValueError, TypeError, RuntimeError):
        result = cast("str", sr_from_epsg(int(code)).ExportToWkt())
    return result


def declared_crs_wkt(
    attributes_of: Callable[[str], Mapping[str, Any]],
) -> str | None:
    """The CRS that a file declares on one of its variables, as WKT.

    Looks at the variables `projected_coordinate_system`, `crs` and `spatial_ref`, in that order.
    The first one that says anything about a CRS decides, also when that cannot be converted. One
    that says nothing is passed over, so an empty placeholder does not hide a real CRS behind it.

    Args:
        attributes_of: Answers the attributes of a variable by its name, and an empty mapping for a
            name the file does not have.

    Returns:
        str | None: The WKT, or `None` when no variable declares a CRS that can be used.

    Examples:
        - D-Flow FM names no projection, and gives the EPSG code beside it:
            ```python
            >>> from pyramids.base.crs import epsg_from_wkt
            >>> from pyramids.netcdf.ugrid.io import declared_crs_wkt
            >>> file = {
            ...     "projected_coordinate_system": {
            ...         "grid_mapping_name": "Unknown projected",
            ...         "epsg": 28992,
            ...     }
            ... }
            >>> epsg_from_wkt(declared_crs_wkt(lambda name: file.get(name, {})))
            28992

            ```
        - It writes the code 0 when the model has no CRS:
            ```python
            >>> from pyramids.netcdf.ugrid.io import declared_crs_wkt
            >>> file = {"crs": {"grid_mapping_name": "Unknown projected", "epsg": 0}}
            >>> print(declared_crs_wkt(lambda name: file.get(name, {})))
            None

            ```
    """
    wkt = None
    for name in ("projected_coordinate_system", "crs", "spatial_ref"):
        matched, wkt = _crs_wkt_from_grid_mapping_attrs(attributes_of(name))
        if matched:
            break
    return wkt


def _detect_crs(scan: _MeshArrayScan, node_x_var: str) -> str | None:
    """Detect the CRS of a mesh from its node coordinates, or from what the file declares.

    Args:
        scan: One-pass scan of the root group's arrays and their attributes.
        node_x_var: Name of the node x-coordinate variable.

    Returns:
        str | None: The WKT of the spatial reference GDAL gives the node x-coordinate, else the
            one of :func:`declared_crs_wkt`, else `None`.
    """
    node_x_arr = scan.open(node_x_var)
    srs = None if node_x_arr is None else node_x_arr.GetSpatialRef()
    if srs is None:
        result = declared_crs_wkt(scan.attrs_of)
    else:
        result = cast("str", srs.ExportToWkt())
    return result


def _get_or_create_dimension(rg: gdal.Group, name: str, size: int) -> Any:
    """Return the root-group dimension ``name`` if it exists, else create it with ``size``.

    Lets several topology writers share one dimension (notably the ``Two`` pair dimension)
    when they are composed into a single group -- a coupled 1D2D model or a combined
    mesh1d + network1d file -- without a duplicate-name error (issues #1738, #1739).

    Args:
        rg: GDAL root group.
        name: Dimension name.
        size: Size to create it with, if it does not already exist.

    Returns:
        The existing or newly created GDAL dimension.
    """
    for dim in rg.GetDimensions():
        if dim.GetName() == name:
            return dim
    return rg.CreateDimension(name, None, None, size)


def _write_mesh_topology_variable(
    rg: gdal.Group, mesh_name: str, attrs: dict[str, Any]
) -> Any:
    """Create the scalar ``mesh_topology`` variable carrying ``attrs``; return its dimension.

    The UGRID topology variable is a scalar ``Int32`` whose attributes (``cf_role``,
    ``topology_dimension``, the connectivity/coordinate/geometry variable names) describe the
    mesh. Shared by the 2D, 1D and network writers so the scalar-variable boilerplate -- the
    ``{mesh_name}_scalar`` dimension, the array, the attribute write, the ``[0]`` fill -- lives
    in one place.

    Args:
        rg: GDAL root group to write into.
        mesh_name: Name for the topology variable.
        attrs: The UGRID attributes to attach to it.

    Returns:
        The scalar GDAL dimension the topology variable sits on (needed by
        :func:`_write_crs_variable`).
    """
    topo_dim = rg.CreateDimension(f"{mesh_name}_scalar", None, None, 1)
    topo_arr = rg.CreateMDArray(
        mesh_name, [topo_dim], gdal.ExtendedDataType.Create(gdal.GDT_Int32)
    )
    write_attributes_to_md_array(topo_arr, attrs)
    topo_arr.Write(np.array([0], dtype=np.int32))
    return topo_dim


def _write_coordinate_pair(
    rg: gdal.Group,
    x_name: str,
    y_name: str,
    dim: Any,
    x: np.ndarray,
    y: np.ndarray,
    crs_wkt: str | None,
) -> None:
    """Write an x/y coordinate-array pair with CF ``axis`` metadata derived from ``crs_wkt``.

    Shared by every UGRID writer for its node (and, in 2D, face) and network-geometry
    coordinates, so the geographic-vs-projected axis handling is defined once.

    Args:
        rg: GDAL root group to write into.
        x_name: Name of the x-coordinate array.
        y_name: Name of the y-coordinate array.
        dim: The GDAL dimension the pair is indexed by.
        x: The x-coordinate values.
        y: The y-coordinate values.
        crs_wkt: WKT CRS string, or ``None``; decides the CF ``units`` / ``standard_name``.
    """
    srs = srs_from_wkt(crs_wkt)
    is_geographic: bool | None = None if srs is None else bool(srs.IsGeographic())
    _write_coord_array(rg, x_name, [dim], x, axis="x", is_geographic=is_geographic)
    _write_coord_array(rg, y_name, [dim], y, axis="y", is_geographic=is_geographic)


def write_ugrid_topology(
    rg: gdal.Group,
    mesh: Mesh2d,
    mesh_name: str = DEFAULT_MESH_NAME,
    crs_wkt: str | None = None,
    write_crs: bool = True,
) -> dict[str, Any]:
    """Write UGRID topology to a GDAL root group.

    Creates the topology variable, node coordinate arrays,
    connectivity arrays, and optional face/edge center coordinates.
    Uses cf.write_attributes_to_md_array for all attribute writing.

    When ``crs_wkt`` is given, the node/face coordinate arrays gain CF
    ``axis`` / ``standard_name`` / ``units`` (degrees for a geographic CRS, metres for
    a projected one) and the ``crs`` variable carries a ``grid_mapping_name``, so the
    unstructured mesh is CF-discoverable like the structured writers (#1017).

    Args:
        rg: GDAL root group to write into.
        mesh: Mesh2d instance.
        mesh_name: Name for the topology variable.
        crs_wkt: WKT CRS string (optional).
        write_crs: Whether to write the ``crs`` grid-mapping variable here. ``True`` (the
            default) writes it; ``False`` lets a composing writer (a coupled 1D2D or combined
            1D model) own the single shared ``crs`` when this topology is one of several.

    Returns:
        Dict mapping dimension names to GDAL dimension objects,
        for use when writing data variables.
    """
    dims: dict[str, Any] = {}

    n_node_dim = rg.CreateDimension(f"{mesh_name}_nNodes", None, None, mesh.n_node)
    n_face_dim = rg.CreateDimension(f"{mesh_name}_nFaces", None, None, mesh.n_face)
    dims[f"{mesh_name}_nNodes"] = n_node_dim
    dims[f"{mesh_name}_nFaces"] = n_face_dim

    fnc = mesh.face_node_connectivity
    max_fn_dim = rg.CreateDimension(
        f"{mesh_name}_nMaxFaceNodes",
        None,
        None,
        fnc.max_nodes_per_element,
    )
    two_dim = _get_or_create_dimension(rg, "Two", 2)

    topo_attrs = {
        "cf_role": "mesh_topology",
        "topology_dimension": 2,
        "node_coordinates": f"{mesh_name}_node_x {mesh_name}_node_y",
        "face_node_connectivity": f"{mesh_name}_face_nodes",
    }
    if mesh.edge_node_connectivity is not None:
        topo_attrs["edge_node_connectivity"] = f"{mesh_name}_edge_nodes"
    if mesh.has_face_coords:
        topo_attrs["face_coordinates"] = f"{mesh_name}_face_x {mesh_name}_face_y"
    topo_dim = _write_mesh_topology_variable(rg, mesh_name, topo_attrs)

    _write_coordinate_pair(
        rg,
        f"{mesh_name}_node_x",
        f"{mesh_name}_node_y",
        n_node_dim,
        mesh.node_x,
        mesh.node_y,
        crs_wkt,
    )

    _write_connectivity_array(
        rg,
        f"{mesh_name}_face_nodes",
        [n_face_dim, max_fn_dim],
        fnc,
    )

    if mesh.edge_node_connectivity is not None:
        enc = mesh.edge_node_connectivity
        n_edge_dim = rg.CreateDimension(
            f"{mesh_name}_nEdges",
            None,
            None,
            enc.n_elements,
        )
        dims[f"{mesh_name}_nEdges"] = n_edge_dim
        _write_connectivity_array(
            rg,
            f"{mesh_name}_edge_nodes",
            [n_edge_dim, two_dim],
            enc,
        )

    if mesh.has_face_coords:
        _write_coordinate_pair(
            rg,
            f"{mesh_name}_face_x",
            f"{mesh_name}_face_y",
            n_face_dim,
            cast("np.typing.NDArray", mesh.face_x),
            cast("np.typing.NDArray", mesh.face_y),
            crs_wkt,
        )

    if crs_wkt is not None and write_crs:
        _write_crs_variable(rg, crs_wkt, topo_dim)

    return dims


def write_ugrid_1d_topology(
    rg: gdal.Group,
    mesh: Mesh1d,
    mesh_name: str = DEFAULT_MESH_NAME,
    crs_wkt: str | None = None,
    write_crs: bool = True,
    coordinate_space: str | None = None,
) -> dict[str, Any]:
    """Write a 1D UGRID topology (nodes + edges, no faces) to a GDAL root group.

    The 1D counterpart of :func:`write_ugrid_topology`. A :class:`Mesh1d` has no faces, so
    this writes ``topology_dimension: 1`` with an ``edge_node_connectivity`` and no
    ``face_node_connectivity`` / ``nFaces`` dimension (issue #1700). The edge table is
    written through the shared :func:`_write_connectivity_array`, which honours the
    connectivity's ``original_start_index`` exactly as the 2D path does, and the coordinate
    arrays gain the same CF ``axis`` / ``standard_name`` / ``units`` so a 1D mesh is as
    CF-discoverable as a 2D one.

    Args:
        rg: GDAL root group to write into.
        mesh: The 1D mesh (:class:`Mesh1d`) to serialise.
        mesh_name: Name for the topology variable.
        crs_wkt: WKT CRS string (optional); when given, a ``crs`` grid-mapping variable is
            written and the node coordinates gain CF geographic/projected metadata.
        write_crs: Whether to write the ``crs`` grid-mapping variable here. ``True`` (the
            default) writes it; ``False`` lets a composing writer (the combined 1D model) own
            the single shared ``crs`` when this discretisation sits beside a branch network.
        coordinate_space: Name of the branch network this discretisation references, written
            as the mesh topology's ``coordinate_space`` attribute (the Deltares ``network1d``
            link). ``None`` (the default) writes a standalone 1D topology with no such link;
            set only by the combined 1D writer (#1739).

    Returns:
        Dict mapping the ``{mesh_name}_nNodes`` and ``{mesh_name}_nEdges`` dimension names to
        their GDAL dimension objects, for use when writing node/edge data variables.
    """
    dims: dict[str, Any] = {}

    n_node_dim = rg.CreateDimension(f"{mesh_name}_nNodes", None, None, mesh.n_node)
    dims[f"{mesh_name}_nNodes"] = n_node_dim

    enc = mesh.edge_node_connectivity
    n_edge_dim = rg.CreateDimension(f"{mesh_name}_nEdges", None, None, enc.n_elements)
    dims[f"{mesh_name}_nEdges"] = n_edge_dim
    two_dim = _get_or_create_dimension(rg, "Two", 2)

    topo_attrs_1d = {
        "cf_role": "mesh_topology",
        "topology_dimension": 1,
        "node_coordinates": f"{mesh_name}_node_x {mesh_name}_node_y",
        "edge_node_connectivity": f"{mesh_name}_edge_nodes",
    }
    if coordinate_space is not None:
        # Links the discretisation to its branch network (Deltares UGRID network1d);
        # set only by the combined 1D writer (#1739).
        topo_attrs_1d["coordinate_space"] = coordinate_space
    topo_dim = _write_mesh_topology_variable(rg, mesh_name, topo_attrs_1d)
    _write_coordinate_pair(
        rg,
        f"{mesh_name}_node_x",
        f"{mesh_name}_node_y",
        n_node_dim,
        mesh.node_x,
        mesh.node_y,
        crs_wkt,
    )

    _write_connectivity_array(
        rg,
        f"{mesh_name}_edge_nodes",
        [n_edge_dim, two_dim],
        enc,
    )

    if crs_wkt is not None and write_crs:
        _write_crs_variable(rg, crs_wkt, topo_dim)

    return dims


def _write_branch_ids(
    rg: gdal.Group, name: str, branch_dim: Any, branch_ids: np.ndarray
) -> None:
    """Write per-branch identifiers, as an integer array when integer-typed else a string array."""
    ids = np.asarray(branch_ids)
    if np.issubdtype(ids.dtype, np.integer):
        # 64-bit, not 32-bit: `np.asarray` of a Python int list is int64 on a 64-bit platform,
        # and narrowing to int32 would silently wrap any id >= 2**31 (review L1). Non-integer
        # ids (strings, or anything else) take the string path below.
        arr = rg.CreateMDArray(
            name, [branch_dim], gdal.ExtendedDataType.Create(gdal.GDT_Int64)
        )
        arr.Write(ids.astype(np.int64))
    else:
        arr = rg.CreateMDArray(name, [branch_dim], gdal.ExtendedDataType.CreateString())
        arr.Write([str(value) for value in ids.tolist()])
    write_attributes_to_md_array(arr, {"cf_role": "branch_id"})


def write_ugrid_network1d(
    rg: gdal.Group,
    network: Network,
    mesh_name: str = DEFAULT_MESH_NAME,
    crs_wkt: str | None = None,
    write_crs: bool = True,
) -> dict[str, Any]:
    """Write a standalone 1D branch network (the ``network1d`` layer) to a GDAL root group.

    Serialises a :class:`~pyramids.netcdf.ugrid.branches.Network` -- the polylines above a 1D
    discretisation -- following the UGRID 1D / Deltares ``network1d`` edge-geometry idiom
    (issue #1702). It writes exactly what the ``Network`` carries: the flat, concatenated
    branch-vertex coordinates, the per-branch vertex count, the branch identifiers, and the
    optional per-branch declared length, under a ``topology_dimension: 1`` topology variable
    with a line ``edge_geometry`` container.

    The junction-node ``network_edge_node`` topology of the full Deltares schema is **not**
    written: a ``Network`` stores branch geometry, not explicit junction nodes, so writing one
    would mean fabricating topology the object never captured. The branch layer that a
    ``Network`` does hold round-trips in full.

    Args:
        rg: GDAL root group to write into.
        network: The branch network to serialise.
        mesh_name: Name for the network topology variable (conventionally ``"network1d"``).
        crs_wkt: WKT CRS string (optional); when given, a ``crs`` grid-mapping variable is
            written and the geometry coordinates gain CF geographic/projected metadata.
        write_crs: Whether to write the ``crs`` grid-mapping variable here. ``True`` (the
            default) writes it; ``False`` lets a composing writer (the combined 1D model) own
            the single shared ``crs`` when this branch layer sits beside a discretisation.

    Returns:
        Dict mapping the ``{mesh_name}_nBranches`` and ``{mesh_name}_nGeometryNodes``
        dimension names to their GDAL dimension objects.
    """
    dims: dict[str, Any] = {}
    n_branch_dim = rg.CreateDimension(
        f"{mesh_name}_nBranches", None, None, network.n_branch
    )
    n_geom_dim = rg.CreateDimension(
        f"{mesh_name}_nGeometryNodes", None, None, network.n_vertex
    )
    dims[f"{mesh_name}_nBranches"] = n_branch_dim
    dims[f"{mesh_name}_nGeometryNodes"] = n_geom_dim

    topo_dim = _write_mesh_topology_variable(
        rg,
        mesh_name,
        {
            "cf_role": "mesh_topology",
            "topology_dimension": 1,
            "edge_dimension": f"{mesh_name}_nBranches",
            "edge_geometry": f"{mesh_name}_geometry",
            "node_coordinates": f"{mesh_name}_geom_x {mesh_name}_geom_y",
        },
    )

    geom_arr = rg.CreateMDArray(
        f"{mesh_name}_geometry",
        [topo_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Int32),
    )
    write_attributes_to_md_array(
        geom_arr,
        {
            "geometry_type": "line",
            "node_count": f"{mesh_name}_geom_node_count",
            "node_coordinates": f"{mesh_name}_geom_x {mesh_name}_geom_y",
        },
    )
    geom_arr.Write(np.array([0], dtype=np.int32))

    _write_coordinate_pair(
        rg,
        f"{mesh_name}_geom_x",
        f"{mesh_name}_geom_y",
        n_geom_dim,
        network.geom_x,
        network.geom_y,
        crs_wkt,
    )

    count_arr = rg.CreateMDArray(
        f"{mesh_name}_geom_node_count",
        [n_branch_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Int32),
    )
    write_attributes_to_md_array(
        count_arr, {"long_name": "number of geometry nodes per branch"}
    )
    count_arr.Write(np.asarray(network.vertices_per_branch, dtype=np.int32))

    _write_branch_ids(rg, f"{mesh_name}_branch_id", n_branch_dim, network.branch_ids)

    if network.edge_length is not None:
        length_arr = rg.CreateMDArray(
            f"{mesh_name}_edge_length",
            [n_branch_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        write_attributes_to_md_array(
            length_arr, {"long_name": "branch length", "units": "m"}
        )
        length_arr.Write(np.asarray(network.edge_length, dtype=np.float64))

    if crs_wkt is not None and write_crs:
        _write_crs_variable(rg, crs_wkt, topo_dim)

    return dims


#: Name of the variable holding a coupled model's per-contact identifiers, and the value of the
#: ``contact_ids`` pointer attribute that makes it discoverable (issue #1751). Matches the name
#: both Deltares writers use, so a D-Flow FM consumer finds it where it expects to.
CONTACT_IDS_VAR = "link1d2d_ids"


def write_ugrid_1d2d(
    rg: gdal.Group,
    model: Mesh1d2d,
    mesh1d_name: str = DEFAULT_MESH1D_NAME,
    mesh2d_name: str = DEFAULT_MESH_NAME,
    crs_wkt: str | None = None,
) -> None:
    """Write a coupled 1D2D model (two meshes + their contacts) into one GDAL root group.

    Emits the ``mesh1d`` discretisation (:func:`write_ugrid_1d_topology`), the ``mesh2d``
    surface (:func:`write_ugrid_topology`), and a ``mesh_topology_contact`` variable
    ``link1d2d`` holding the ``(n_contact, 2)`` index table -- column 0 the 1D node, column 1
    the 2D face, both 0-based positional with ``start_index: 0`` -- whose ``contact`` attribute
    names the two topologies and their locations (issue #1738). The two topologies share the
    ``Two`` dimension and a single ``crs`` grid-mapping variable, written once here rather than by
    either sub-topology (which run with ``write_crs=False``).

    When the model carries per-contact ids, they go into a :data:`CONTACT_IDS_VAR` variable, and
    ``link1d2d`` additionally gains a ``contact_ids`` attribute holding that variable's name. The
    pointer is what makes the ids reachable: the UGRID contacts convention has a reader follow it
    rather than guess a name, so writing the array without it left the ids in the file but
    unreachable, and a round trip came back with none (issue #1751). A model carrying no ids gets
    neither the variable nor the attribute, so a reader sees no dangling pointer. The ids' own
    layout follows their dtype -- integer ids land as ``Int64``, anything else is stringified and
    lands as ``String`` -- in both cases one-dimensional over ``{mesh1d}_{mesh2d}_nContacts``.

    Known deviation, measured rather than assumed: Deltares writes the ids as
    ``char(nLink1D2D_edge, idstrlength)``, which GDAL's multidimensional API cannot express --
    probing it, a string array comes back ``String`` (NC_STRING) and a two-dimensional byte array
    comes back ``Byte`` (NC_BYTE), neither of which is NC_CHAR. The layout therefore stays
    NC_STRING; only the discoverability half of the convention, which is what blocked a reader, is
    reproduced. ``contact_type`` and ``contact_long_names`` are not written at all, because
    :class:`~pyramids.netcdf.ugrid.mesh1d2d.Mesh1d2d` carries no such fields and inventing values
    would be worse than omitting the pointers.

    Args:
        rg: GDAL root group to write into.
        model: The coupled model (:class:`~pyramids.netcdf.ugrid.mesh1d2d.Mesh1d2d`).
        mesh1d_name: Name for the 1D topology variable. Defaults to ``"mesh1d"``.
        mesh2d_name: Name for the 2D topology variable. Defaults to ``"mesh2d"``.
        crs_wkt: WKT CRS string (optional); when given, one shared ``crs`` variable is written
            and both meshes' coordinates gain CF geographic/projected metadata.
    """
    write_ugrid_1d_topology(rg, model.mesh1d, mesh1d_name, crs_wkt, write_crs=False)
    write_ugrid_topology(rg, model.mesh2d, mesh2d_name, crs_wkt, write_crs=False)

    n_contact_dim = rg.CreateDimension(
        f"{mesh1d_name}_{mesh2d_name}_nContacts", None, None, model.n_contact
    )
    two_dim = _get_or_create_dimension(rg, "Two", 2)
    contact_arr = rg.CreateMDArray(
        "link1d2d",
        [n_contact_dim, two_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Int64),
    )
    table = np.column_stack(
        (
            np.asarray(model.contact_1d_node, dtype=np.int64),
            np.asarray(model.contact_2d_face, dtype=np.int64),
        )
    )
    contact_arr.Write(np.ascontiguousarray(table))
    contact_attrs: dict[str, Any] = {
        "cf_role": "mesh_topology_contact",
        "contact": f"{mesh1d_name}: node {mesh2d_name}: face",
        "start_index": 0,
    }
    if model.contact_ids is not None:
        # The UGRID contacts convention makes the ids discoverable through a pointer attribute
        # on the contact variable, not by a reserved name a reader has to guess (issue #1751).
        # Both independent Deltares writers emit exactly this -- HYDROLIB-core
        # `hydrolib/core/dflowfm/net/writer.py` and openearth/delft3dfmpy `io/UgridWriter.py`
        # set `contact_ids = "link1d2d_ids"`. Without it a conforming reader returns no ids even
        # though the array is in the file, which is what #1751 reported.
        contact_attrs["contact_ids"] = CONTACT_IDS_VAR
    write_attributes_to_md_array(contact_arr, contact_attrs)

    if model.contact_ids is not None:
        ids = np.asarray(model.contact_ids)
        if np.issubdtype(ids.dtype, np.integer):
            id_arr = rg.CreateMDArray(
                CONTACT_IDS_VAR,
                [n_contact_dim],
                gdal.ExtendedDataType.Create(gdal.GDT_Int64),
            )
            id_arr.Write(ids.astype(np.int64))
        else:
            id_arr = rg.CreateMDArray(
                CONTACT_IDS_VAR, [n_contact_dim], gdal.ExtendedDataType.CreateString()
            )
            id_arr.Write([str(value) for value in ids.tolist()])
        write_attributes_to_md_array(id_arr, {"long_name": "contact (link) identifier"})

    if crs_wkt is not None:
        _write_crs_variable(
            rg, crs_wkt, _get_or_create_dimension(rg, f"{mesh1d_name}_scalar", 1)
        )


def write_ugrid_3d_topology(
    rg: gdal.Group,
    mesh: Mesh3d,
    mesh_name: str = DEFAULT_MESH3D_NAME,
    crs_wkt: str | None = None,
    write_crs: bool = True,
) -> dict[str, Any]:
    """Write a general 3-D unstructured cell topology to a GDAL root group (issue #1742).

    A :class:`~pyramids.netcdf.ugrid.mesh3d.Mesh3d` is arbitrary polyhedral cells
    (tet/prism/hex/mixed) with a ragged cell->node connectivity -- not a layered 2-D footprint
    (that is :class:`~pyramids.netcdf.ugrid.models.VolumeTopology`). This writes
    ``topology_dimension: 3`` with node x/y/z coordinates, a ``volume_node_connectivity`` table
    (fill-padded ragged, via the shared connectivity writer, honouring ``original_start_index``)
    and, when present, a per-cell ``volume_types`` element-type tag, following the UGRID 3-D
    convention.

    Args:
        rg: GDAL root group to write into.
        mesh: The 3-D cell mesh to serialise.
        mesh_name: Name for the topology variable. Defaults to ``"mesh3d"``.
        crs_wkt: WKT CRS string (optional).
        write_crs: Whether to write the ``crs`` variable here (``False`` lets a composer own it).

    Returns:
        Dict mapping the ``{mesh_name}_nNodes`` and ``{mesh_name}_nVolumes`` dimension names to
        their GDAL dimension objects.
    """
    dims: dict[str, Any] = {}
    n_node_dim = rg.CreateDimension(f"{mesh_name}_nNodes", None, None, mesh.n_node)
    dims[f"{mesh_name}_nNodes"] = n_node_dim

    cnc = mesh.cell_node_connectivity
    n_cell_dim = rg.CreateDimension(f"{mesh_name}_nVolumes", None, None, cnc.n_elements)
    max_dim = rg.CreateDimension(
        f"{mesh_name}_nMaxVolumeNodes", None, None, cnc.max_nodes_per_element
    )
    dims[f"{mesh_name}_nVolumes"] = n_cell_dim

    topo_dim = _write_mesh_topology_variable(
        rg,
        mesh_name,
        {
            "cf_role": "mesh_topology",
            "topology_dimension": 3,
            "node_coordinates": (
                f"{mesh_name}_node_x {mesh_name}_node_y {mesh_name}_node_z"
            ),
            "volume_node_connectivity": f"{mesh_name}_volume_nodes",
        },
    )
    _write_coordinate_pair(
        rg,
        f"{mesh_name}_node_x",
        f"{mesh_name}_node_y",
        n_node_dim,
        mesh.node_x,
        mesh.node_y,
        crs_wkt,
    )
    z_arr = rg.CreateMDArray(
        f"{mesh_name}_node_z",
        [n_node_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Float64),
    )
    z_arr.Write(np.ascontiguousarray(np.asarray(mesh.node_z, dtype=np.float64)))
    write_attributes_to_md_array(
        z_arr,
        {
            "standard_name": "height",
            "long_name": "z coordinate of mesh nodes",
            "axis": "Z",
        },
    )

    _write_connectivity_array(
        rg, f"{mesh_name}_volume_nodes", [n_cell_dim, max_dim], cnc
    )

    if mesh.cell_types is not None:
        types = np.asarray(mesh.cell_types)
        if np.issubdtype(types.dtype, np.integer):
            t_arr = rg.CreateMDArray(
                f"{mesh_name}_volume_types",
                [n_cell_dim],
                gdal.ExtendedDataType.Create(gdal.GDT_Int64),
            )
            t_arr.Write(types.astype(np.int64))
        else:
            t_arr = rg.CreateMDArray(
                f"{mesh_name}_volume_types",
                [n_cell_dim],
                gdal.ExtendedDataType.CreateString(),
            )
            t_arr.Write([str(value) for value in types.tolist()])
        write_attributes_to_md_array(t_arr, {"long_name": "volume (cell) element type"})

    if crs_wkt is not None and write_crs:
        _write_crs_variable(rg, crs_wkt, topo_dim)

    return dims


def write_mesh_groups(
    rg: gdal.Group,
    groups: dict[str, MeshGroup],
    mesh_name: str = DEFAULT_MESH_NAME,
) -> None:
    """Write named entity sets (groups / zones) to a GDAL root group (issue #1740).

    Each group becomes an ``{mesh_name}_group_{name}`` integer array of its 0-based member
    indices, tagged ``cf_role: mesh_entity_set`` with the ``entity_kind`` (``node`` / ``face``
    / ``edge``) and the ``group_name``, so a named set round-trips as a named set rather than
    collapsing to a per-entity label that loses the name and the kind.

    Args:
        rg: GDAL root group to write into.
        groups: The named groups, keyed by name.
        mesh_name: Name of the mesh the groups belong to, used to prefix the variables.
    """
    for group in groups.values():
        members = np.asarray(group.members, dtype=np.int64)
        dim = rg.CreateDimension(
            f"{mesh_name}_group_{group.name}_nMembers",
            None,
            None,
            int(members.shape[0]),
        )
        arr = rg.CreateMDArray(
            f"{mesh_name}_group_{group.name}",
            [dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Int64),
        )
        arr.Write(np.ascontiguousarray(members))
        write_attributes_to_md_array(
            arr,
            {
                "cf_role": "mesh_entity_set",
                "entity_kind": group.kind,
                "group_name": group.name,
            },
        )


def write_boundary_node_strings(
    rg: gdal.Group,
    strings: list[BoundaryNodeString] | tuple[BoundaryNodeString, ...],
    mesh_name: str = DEFAULT_MESH_NAME,
) -> None:
    """Write declared boundary node-strings to a GDAL root group (issue #1741).

    Each string becomes an ``{mesh_name}_boundary_nodes_{i}`` integer array of its ordered
    0-based node indices, tagged ``cf_role: boundary_node_string`` with a ``boundary_type``
    (``"open"`` / ``"land"`` / ...) and, when named, a ``long_name``. The order of the strings
    and of the nodes within each is preserved -- the grouping a per-node marker cannot carry.

    Args:
        rg: GDAL root group to write into.
        strings: The declared boundary node-strings, in order.
        mesh_name: Name of the mesh the boundaries belong to, used to prefix the variables.
    """
    for index, boundary in enumerate(strings):
        nodes = np.asarray(boundary.nodes, dtype=np.int64)
        dim = rg.CreateDimension(
            f"{mesh_name}_boundary{index}_nNodes", None, None, int(nodes.shape[0])
        )
        arr = rg.CreateMDArray(
            f"{mesh_name}_boundary_nodes_{index}",
            [dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Int64),
        )
        arr.Write(np.ascontiguousarray(nodes))
        attrs: dict[str, Any] = {
            "cf_role": "boundary_node_string",
            "boundary_type": boundary.kind,
        }
        if boundary.name is not None:
            attrs["long_name"] = boundary.name
        write_attributes_to_md_array(arr, attrs)


def write_ugrid_1d_model(
    rg: gdal.Group,
    mesh1d: Mesh1d,
    network: Network,
    mesh1d_name: str = DEFAULT_MESH1D_NAME,
    network_name: str = "network1d",
    crs_wkt: str | None = None,
    write_crs: bool = True,
) -> dict[str, Any]:
    """Write a 1D discretisation together with its branch network into one group (#1739).

    Emits the ``network1d`` branch layer (:func:`write_ugrid_network1d`) and the ``mesh1d``
    discretisation (:func:`write_ugrid_1d_topology`) that references it through the mesh1d
    topology's ``coordinate_space`` attribute, sharing one ``Two`` dimension and a single
    ``crs`` grid-mapping variable (written once here, not by either sub-topology). This is the
    "write both together" primitive neither #1700 (discretisation) nor #1702 (branch layer)
    covered, so a Deltares ``net.nc`` round-trips with its branches intact.

    Args:
        rg: GDAL root group to write into.
        mesh1d: The 1D discretisation (:class:`~pyramids.netcdf.ugrid.mesh1d.Mesh1d`).
        network: The branch layer (:class:`~pyramids.netcdf.ugrid.branches.Network`).
        mesh1d_name: Name for the discretisation topology variable. Defaults to ``"mesh1d"``.
        network_name: Name for the branch-network topology variable. Defaults to ``"network1d"``.
        crs_wkt: WKT CRS string (optional); when given, one shared ``crs`` variable is written.
        write_crs: Whether to write the shared ``crs`` variable here. ``False`` lets a larger
            composed writer own it.

    Returns:
        The ``mesh1d`` node/edge dimensions, so a caller can write the discretisation's data
        variables against them.
    """
    write_ugrid_network1d(rg, network, network_name, crs_wkt, write_crs=False)
    dims = write_ugrid_1d_topology(
        rg,
        mesh1d,
        mesh1d_name,
        crs_wkt,
        write_crs=False,
        coordinate_space=network_name,
    )
    if crs_wkt is not None and write_crs:
        _write_crs_variable(
            rg, crs_wkt, _get_or_create_dimension(rg, f"{network_name}_scalar", 1)
        )
    return dims


def _write_crs_variable(
    rg: gdal.Group,
    crs_wkt: str,
    scalar_dim: Any,
) -> None:
    """Write the CF ``crs`` grid-mapping variable.

    Always carries ``crs_wkt`` / ``spatial_ref`` (the WKT). When the projection is
    recognised by :func:`pyramids.netcdf.cf.srs_to_grid_mapping`, it also carries the CF
    ``grid_mapping_name`` and projection params (``false_easting``, ellipsoid, ...) — a
    reader keys off ``grid_mapping_name`` to recognise the variable as a grid mapping. A
    projected CRS outside the CF table is left ``crs_wkt``-only rather than mislabelled
    with the ``latitude_longitude`` fallback name.

    Args:
        rg: GDAL root group.
        crs_wkt: WKT CRS string.
        scalar_dim: Scalar dimension for the CRS variable.
    """
    crs_arr = rg.CreateMDArray(
        "crs",
        [scalar_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Int32),
    )
    crs_arr.Write(np.array([0], dtype=np.int32))
    attrs: dict[str, Any] = {"crs_wkt": crs_wkt, "spatial_ref": crs_wkt}
    srs = srs_from_wkt(crs_wkt)
    if srs is not None:
        # A CF grid_mapping variable is identified by its `grid_mapping_name` (+ params);
        # `grid_mapping_var_attrs` returns those for a recognized projection and {} for a
        # projected CRS outside cf's table (avoiding the mislabelling lon/lat fallback).
        attrs.update(
            {k: v for k, v in grid_mapping_var_attrs(srs).items() if k not in attrs}
        )
    write_attributes_to_md_array(crs_arr, attrs)


def _write_coord_array(
    rg: gdal.Group,
    name: str,
    dims: list,
    data: np.ndarray,
    *,
    axis: str | None = None,
    is_geographic: bool | None = None,
) -> None:
    """Write a coordinate array to the GDAL group.

    Args:
        rg: GDAL root group.
        name: Variable name.
        dims: List of GDAL dimensions.
        data: 1D numpy array of coordinate values.
        axis: ``"x"`` or ``"y"`` to stamp CF ``axis``/``standard_name``/``units`` via
            :func:`pyramids.netcdf.cf.build_coordinate_attrs`, or None for a bare array.
        is_geographic: True for a geographic CRS (degrees), False for projected
            (metres), None when there is no CRS. Only used when ``axis`` is set.
    """
    md_arr = rg.CreateMDArray(
        name,
        dims,
        gdal.ExtendedDataType.Create(gdal.GDT_Float64),
    )
    md_arr.Write(data.astype(np.float64))
    if axis is not None:
        write_attributes_to_md_array(
            md_arr, build_coordinate_attrs(axis, is_geographic)
        )


def _write_connectivity_array(
    rg: gdal.Group,
    name: str,
    dims: list,
    conn: Connectivity,
) -> None:
    """Write a connectivity array to the GDAL group.

    Args:
        rg: GDAL root group.
        name: Variable name.
        dims: List of GDAL dimensions.
        conn: Connectivity instance.
    """
    md_arr = rg.CreateMDArray(
        name,
        dims,
        gdal.ExtendedDataType.Create(gdal.GDT_Int32),
    )
    # `astype` already returns a fresh, writable array (mutated below), so the extra `.copy()`
    # only duplicated the connectivity array for no benefit (#982).
    out_data = conn.data.astype(np.int32)
    file_fill = -999
    out_data[out_data == conn.fill_value] = file_fill
    if conn.original_start_index != 0:
        valid = out_data != file_fill
        out_data[valid] += conn.original_start_index

    # Attributes BEFORE the data, as in `write_ugrid_data_variable`: netCDF refuses a fill value
    # once a variable holds data, which left an empty `_FillValue` on disk (#1856).
    write_attributes_to_md_array(
        md_arr,
        {
            "cf_role": conn.cf_role,
            "start_index": conn.original_start_index,
            "_FillValue": file_fill,
        },
    )
    md_arr.Write(out_data)


def _extra_dimension(rg: gdal.Group, dims: dict[str, Any], name: str, size: int) -> Any:
    """GDAL dimension for a non-time, non-element axis of a data variable.

    A variable may carry a leading axis that is neither time nor the mesh-element axis -- the
    ``coefficient`` axis a :meth:`pyramids.netcdf.ugrid.engines.selection._MeshSelection.polyfit` / ``curvefit`` result replaces the time
    axis with, or a layer axis. Without a dimension for it the variable's array rank exceeds
    the dimension list and GDAL rejects the write with ``RuntimeError: Illegal numpy array
    rank N``.

    A dimension already created under `name` at the same `size` is reused, so variables that
    share such an axis share one dimension. When the group already holds a dimension of that
    name at a different size -- two fits of different degree in one dataset -- a size suffix
    keeps the name unique, since a GDAL group cannot hold two dimensions with the same name.

    Args:
        rg: The GDAL root group the dimension is created in.
        dims: The name→dimension cache shared across the write; updated in place.
        name: The dimension's intended on-disk name (e.g. ``"coefficient"``).
        size: The axis length.

    Returns:
        The GDAL dimension object to index this axis with.
    """
    # Walk the base name and its size-suffixed variants (`coefficient`, `coefficient2`, ...):
    # reuse the first whose size matches, otherwise create at the first name not yet taken.
    # Keying reuse on the base name alone would miss a `coefficient2` already created for this
    # size and make a redundant third dimension.
    #
    # Reuse keys on name + size only, so two conceptually distinct axes that happen to share a
    # name and length share one dimension. That is safe here because these extra dimensions are
    # bare axis labels with no coordinate values attached -- a shared label of equal length is
    # interchangeable. If coordinate values are ever attached to such an axis, switch to an
    # identity that cannot alias (e.g. a per-axis key) instead of this name+size match.
    unique = name
    suffix = 1
    while unique in dims:
        if dims[unique].GetSize() == size:
            return dims[unique]
        suffix += 1
        unique = f"{name}{suffix}"
    created = rg.CreateDimension(unique, None, None, size)
    dims[unique] = created
    return created


def element_dimensions(
    topology: Mapping[str, Any],
    arrays: Mapping[str, tuple[Sequence[str | None], str | None]],
    dimensions_of: Callable[[str], Sequence[str]],
    file_dimensions: Collection[str],
) -> dict[str, str]:
    """The dimension that holds each kind of element, by the names the file gives them.

    A file names its dimensions as it likes, so its topology is asked, in this order:

    1. `face_dimension` or `edge_dimension`, where it declares one.
    2. The dimension that the coordinates share with the connectivity table. The coordinates of a
       mesh that moves have one for time as well, and the table has one for the corners.
    3. Without a table, the last dimension of the coordinates that does not name time.
    4. Without coordinates, the first dimension of the table.

    Args:
        topology: The attributes of the topology variable.
        arrays: For each location, its coordinate arrays and its table. A `None` or an empty name is
            passed over.
        dimensions_of: The dimension names of an array, empty when the file does not have it.
        file_dimensions: The dimensions of the file. A declared name that is not one of them is not
            used: renaming a dimension leaves the attribute as it was.

    Returns:
        dict[str, str]: The name for each location that has one.

    Examples:
        - A mesh that moves, whose table has the faces second:
            ```python
            >>> from pyramids.netcdf.ugrid.io import element_dimensions
            >>> dims = {
            ...     "node_x": ["step", "nodes"],
            ...     "face_x": ["step", "cells"],
            ...     "face_nodes": ["corners", "cells"],
            ... }
            >>> element_dimensions(
            ...     {},
            ...     {"node": (["node_x"], None), "face": (["face_x"], "face_nodes")},
            ...     lambda name: dims.get(name, []),
            ...     {"step", "nodes", "cells", "corners"},
            ... )
            {'node': 'nodes', 'face': 'cells'}

            ```
    """
    result = {}
    for location, (coordinates, table) in arrays.items():
        declared = str(topology.get(f"{location}_dimension"))
        rows = list(dimensions_of(table)) if table else []
        points = (list(dimensions_of(name)) for name in coordinates if name)
        point = next(filter(None, points), [])
        shared = [dim for dim in point if dim in rows]
        not_time = [dim for dim in point if not _names_time(dim)]
        if declared in file_dimensions:
            result[location] = declared
        elif point:
            result[location] = (shared or not_time or point)[-1]
        elif rows:
            result[location] = rows[0]
    return result


def _element_dimensions(rg: gdal.Group, topo_info: MeshTopologyInfo) -> dict[str, str]:
    """The dimension that holds each kind of element in a file, from :func:`element_dimensions`.

    It is also what keeps a per-node bed level, a 1-D array with a CF vertical `standard_name`, from
    being read as the layer coordinate (issue #1743).

    Args:
        rg: GDAL root group.
        topo_info: The parsed topology record naming the arrays of the mesh. What it has in
            `element_dimensions` was found in another way, and is kept.

    Returns:
        dict[str, str]: The name for each location that has one. Empty when the topology names no
        array that the file has.
    """

    def dimensions_of(name: str) -> list[str]:
        """The dimension names of an array, empty when the file does not have it."""
        arr = open_mdarray(rg, name)
        return [] if arr is None else [dim.GetName() for dim in arr.GetDimensions()]

    topology = open_mdarray(rg, topo_info.mesh_name)
    info = topo_info
    found = element_dimensions(
        {} if topology is None else _read_attributes(topology),
        {
            "node": ([info.node_x_var, info.node_y_var], None),
            "face": ([info.face_x_var, info.face_y_var], info.face_node_var),
            "edge": ([info.edge_x_var, info.edge_y_var], info.edge_node_var),
        },
        dimensions_of,
        {dim.GetName() for dim in rg.GetDimensions() or []},
    )
    return {**found, **info.element_dimensions}


def _dimension_list(
    rg: gdal.Group,
    var: MeshVariable,
    mesh_name: str,
    dims: dict[str, Any],
    data: np.ndarray,
) -> list:
    """GDAL dimension list for a data variable's axes (one per axis, element axis last).

    Built positionally so a variable with extra leading axes that are neither time nor the
    element axis -- e.g. the ``coefficient`` axis a :meth:`pyramids.netcdf.ugrid.engines.selection._MeshSelection.polyfit` result carries,
    or a ``(time, layer, element)`` stack with both -- is written with the right rank instead of
    tripping GDAL's ``Illegal numpy array rank N``. The trailing axis is always the mesh-element
    (location) axis; each non-trailing axis is the shared ``time`` dimension when it is the time
    axis, otherwise a dimension named from ``var.dimensions`` (or synthesised when the variable
    carries no names).

    Args:
        rg: The GDAL root group dimensions are created in.
        var: The variable whose axes are being mapped.
        mesh_name: Name of the mesh topology variable (used for the element dim name).
        dims: The name->dimension cache shared across the write; updated in place.
        data: The variable's data array (``var.data``, already checked non-``None`` by the
            caller), passed in so its rank and shape need no re-narrowing here.

    Returns:
        The GDAL dimension objects for the variable's axes, element axis last.
    """
    names = var.dimensions if len(var.dimensions) == data.ndim else ()
    time_axis = var.time_axis_index if var.has_time else None
    dim_list = []
    for axis in range(data.ndim - 1):
        if axis == time_axis and "time" in dims:
            dim_list.append(dims["time"])
        else:
            dim_name = names[axis] if names else f"{var.name}_dim{axis}"
            dim_list.append(_extra_dimension(rg, dims, dim_name, data.shape[axis]))

    loc_dim_name = f"{mesh_name}_n{var.location.capitalize()}s"
    if loc_dim_name in dims:
        dim_list.append(dims[loc_dim_name])
    else:
        loc_dim = rg.CreateDimension(loc_dim_name, None, None, var.n_elements)
        dims[loc_dim_name] = loc_dim
        dim_list.append(loc_dim)
    return dim_list


def _network_crs_wkt(rg: gdal.Group) -> str | None:
    """Resolve the CRS WKT a branch layer's file declares, or `None` when it declares none.

    This is :func:`declared_crs_wkt` alone (issues #1752, #2099). Unlike :func:`_detect_crs`, it
    does not ask the coordinates of the layer for a spatial reference.

    Args:
        rg: Root group of an open multidimensional store.

    Returns:
        str | None: The WKT, or `None` when the file declares no CRS that can be used.
    """

    def attributes_of(name: str) -> Mapping[str, Any]:
        """The attributes of a variable. `rg.OpenMDArray` would raise for a missing one."""
        arr = open_mdarray(rg, name)
        return {} if arr is None else _read_attributes(arr)

    return declared_crs_wkt(attributes_of)


def parse_network1d(rg: gdal.Group, mesh_name: str = "network1d") -> Network | None:
    """Rebuild a :class:`Network` from a branch layer in the root group, or `None` (#1752).

    The read counterpart of :func:`write_ugrid_network1d`, so a driver reading a 1D model does
    not hand-roll the UGRID branch layer -- the division ADR-0005 draws, where serialisation
    lives in core and a driver only dispatches. It opens the variables that writer emits
    (`{mesh}_geom_x` / `_geom_y` for the flat vertex geometry, `{mesh}_geom_node_count`
    for the per-branch vertex counts, `{mesh}_branch_id` for the identifiers, and the
    optional `{mesh}_edge_length`) and returns `None` when the file carries no such layer.

    The three geometry variables are what a layer is: miss any one of them and the group is
    treated as carrying no branch layer, so `None` comes back rather than a half-built
    `Network`. The remaining two variables are genuinely optional:

    * `{mesh}_branch_id` absent -- the branches fall back to **positional ids**, `0 ..
      n_branch - 1` taken from the per-branch vertex-count array, so branch order (which is
      what the flat geometry is sliced by) survives even when a file names nothing. Present, it
      is read as written, less the blanks at the end that fill up an id of a fixed width: a string
      array through `Read` (the SWIG bindings reject `ReadAsArray` on a string buffer), a
      numeric one through `ReadAsArray`.
    * `{mesh}_edge_length` absent -- :attr:`Network.edge_length` is `None`, matching a
      writer that emits the variable only for a network that declares lengths.

    The CRS the file declares is read as well and handed to the `Network`, so the parsed layer
    is projected rather than arriving CRS-less inside a dataset that has one -- which is what
    made :meth:`Network.to_geodataframe` yield an unprojected frame (issue #1752). It does not
    live under a `{mesh}_` name: :func:`_network_crs_wkt` scans the grid-mapping variables
    `projected_coordinate_system`, `crs` and `spatial_ref` in that order (the names
    :func:`_detect_crs` already scanned for the mesh), and the first carrying a `crs_wkt` /
    `spatial_ref` WKT or a CF `grid_mapping_name` wins. `crs` is the one pyramids' own
    writer emits; a file declaring no grid mapping leaves :attr:`Network.crs` `None`.

    `mesh_name` is matched exactly and nothing is auto-detected: a file whose branch layer is
    named something else returns `None` under the default, and has to be named explicitly.

    Args:
        rg: GDAL root group.
        mesh_name: Name of the branch-layer topology variable. Defaults to `"network1d"`.

    Returns:
        Network | None: The parsed branch layer -- geometry, identifiers, the optional declared
            lengths and the CRS the file declares -- or `None` when the group has none.

    Examples:
        - Round-trip a two-branch layer and read its geometry back:
            ```python
            >>> import numpy as np, os, tempfile
            >>> from osgeo import gdal
            >>> from pyramids.netcdf.ugrid.branches import Network
            >>> from pyramids.netcdf.ugrid.io import parse_network1d, write_ugrid_network1d
            >>> net = Network(
            ...     branch_ids=["A", "B"],
            ...     geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
            ...     geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
            ...     vertices_per_branch=np.array([3, 2]),
            ...     edge_length=np.array([2.0, 2.0]),
            ... )
            >>> out = os.path.join(tempfile.mkdtemp(), "branches_net.nc")
            >>> ds = gdal.GetDriverByName("netCDF").CreateMultiDimensional(out)
            >>> dims = write_ugrid_network1d(ds.GetRootGroup(), net, "network1d")
            >>> dims, ds = None, None
            >>> ds = gdal.OpenEx(out, gdal.OF_MULTIDIM_RASTER)
            >>> back = parse_network1d(ds.GetRootGroup())
            >>> back.n_branch, back.n_vertex
            (2, 5)
            >>> back.branch_ids.tolist()
            ['A', 'B']
            >>> back.vertices_per_branch.tolist()
            [3, 2]
            >>> back.edge_length.tolist()
            [2.0, 2.0]
            >>> list(back.branch_geometry(1).coords)
            [(0.0, 1.0), (0.0, 3.0)]
            >>> ds = None

            ```
        - A layer written without declared lengths comes back with `edge_length` unset:
            ```python
            >>> import numpy as np, os, tempfile
            >>> from osgeo import gdal
            >>> from pyramids.netcdf.ugrid.branches import Network
            >>> from pyramids.netcdf.ugrid.io import parse_network1d, write_ugrid_network1d
            >>> net = Network(
            ...     branch_ids=[7, 9],
            ...     geom_x=np.array([0.0, 1.0, 2.0, 3.0]),
            ...     geom_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     vertices_per_branch=np.array([2, 2]),
            ... )
            >>> out = os.path.join(tempfile.mkdtemp(), "plain_net.nc")
            >>> ds = gdal.GetDriverByName("netCDF").CreateMultiDimensional(out)
            >>> dims = write_ugrid_network1d(ds.GetRootGroup(), net, "network1d")
            >>> dims, ds = None, None
            >>> ds = gdal.OpenEx(out, gdal.OF_MULTIDIM_RASTER)
            >>> back = parse_network1d(ds.GetRootGroup())
            >>> back.branch_ids.tolist()
            [7, 9]
            >>> back.edge_length is None
            True
            >>> ds = None

            ```
        - A layer written with a grid mapping comes back carrying the CRS, so its vector view
          is projected rather than coordinate-only:
            ```python
            >>> import numpy as np, os, tempfile
            >>> from osgeo import gdal
            >>> from pyproj import CRS
            >>> from pyramids.netcdf.ugrid.branches import Network
            >>> from pyramids.netcdf.ugrid.io import parse_network1d, write_ugrid_network1d
            >>> net = Network(
            ...     branch_ids=["A"],
            ...     geom_x=np.array([0.0, 1.0]),
            ...     geom_y=np.array([0.0, 0.0]),
            ...     vertices_per_branch=np.array([2]),
            ... )
            >>> out = os.path.join(tempfile.mkdtemp(), "crs_net.nc")
            >>> ds = gdal.GetDriverByName("netCDF").CreateMultiDimensional(out)
            >>> dims = write_ugrid_network1d(
            ...     ds.GetRootGroup(), net, "network1d", crs_wkt=CRS.from_epsg(28992).to_wkt()
            ... )
            >>> dims, ds = None, None
            >>> ds = gdal.OpenEx(out, gdal.OF_MULTIDIM_RASTER)
            >>> back = parse_network1d(ds.GetRootGroup())
            >>> back.crs.to_epsg()
            28992
            >>> back.to_geodataframe().crs.to_epsg()
            28992
            >>> ds = None

            ```
        - A group that declares no branch layer under `mesh_name` yields `None`, which is
          also what a layer stored under another name looks like under the default:
            ```python
            >>> import numpy as np, os, tempfile
            >>> from osgeo import gdal
            >>> from pyramids.netcdf.ugrid.branches import Network
            >>> from pyramids.netcdf.ugrid.io import parse_network1d, write_ugrid_network1d
            >>> net = Network(
            ...     branch_ids=["A"],
            ...     geom_x=np.array([0.0, 1.0]),
            ...     geom_y=np.array([0.0, 0.0]),
            ...     vertices_per_branch=np.array([2]),
            ... )
            >>> out = os.path.join(tempfile.mkdtemp(), "named_net.nc")
            >>> ds = gdal.GetDriverByName("netCDF").CreateMultiDimensional(out)
            >>> dims = write_ugrid_network1d(ds.GetRootGroup(), net, "mynetwork")
            >>> dims, ds = None, None
            >>> ds = gdal.OpenEx(out, gdal.OF_MULTIDIM_RASTER)
            >>> parse_network1d(ds.GetRootGroup()) is None
            True
            >>> parse_network1d(ds.GetRootGroup(), "mynetwork").branch_ids.tolist()
            ['A']
            >>> ds = None

            ```

    See Also:
        write_ugrid_network1d: The writer this function reads back.
        pyramids.netcdf.ugrid.dataset.MeshDataset.network: Where a driver hands the parsed layer
            so a read -> write keeps it.
    """
    # Local import breaks the io <-> branches cycle: `branches` imports `write_ugrid_network1d` from
    # this module.
    from pyramids.netcdf.ugrid.branches import Network

    result = None
    geom_x = open_mdarray(rg, f"{mesh_name}_geom_x")
    geom_y = open_mdarray(rg, f"{mesh_name}_geom_y")
    counts = open_mdarray(rg, f"{mesh_name}_geom_node_count")
    if geom_x is not None and geom_y is not None and counts is not None:
        ids_arr = open_mdarray(rg, f"{mesh_name}_branch_id")
        if ids_arr is None:
            branch_ids: list[Any] = list(
                range(int(np.asarray(counts.ReadAsArray()).size))
            )
        elif ids_arr.GetDataType().GetClass() == gdal.GEDTC_STRING:
            # A string array is unreadable through `ReadAsArray` (the SWIG bindings reject the
            # string buffer type); `Read` hands back a Python list instead. D-Flow FM stores ids
            # of a fixed width, and the blanks that fill one up are not part of it.
            branch_ids = [str(value).rstrip() for value in ids_arr.Read()]
        else:
            branch_ids = list(np.asarray(ids_arr.ReadAsArray()))
        length_arr = open_mdarray(rg, f"{mesh_name}_edge_length")
        result = Network(
            branch_ids=branch_ids,
            geom_x=np.asarray(read_unpacked(geom_x)),
            geom_y=np.asarray(read_unpacked(geom_y)),
            vertices_per_branch=np.asarray(counts.ReadAsArray()),
            edge_length=None
            if length_arr is None
            else np.asarray(read_unpacked(length_arr)),
            # The writer emits the grid mapping, so its counterpart reads it: without this the
            # branch layer arrives CRS-less inside a dataset that has one, and
            # `Network.to_geodataframe()` yields an unprojected frame (issue #1752).
            crs=_network_crs_wkt(rg),
        )
    return result


def write_ugrid_data_variable(
    rg: gdal.Group,
    var: MeshVariable,
    mesh_name: str,
    dims: dict[str, Any],
) -> None:
    """Write a single data variable to the GDAL group.

    Args:
        rg: GDAL root group.
        var: MeshVariable instance.
        mesh_name: Name of the mesh topology variable.
        dims: Dict mapping dimension names to GDAL dimension objects.
    """
    if var.data is None:
        return

    dim_list = _dimension_list(rg, var, mesh_name, dims, var.data)

    dtype_map = {
        np.dtype("float64"): gdal.GDT_Float64,
        np.dtype("float32"): gdal.GDT_Float32,
        np.dtype("int64"): gdal.GDT_Int64,
        np.dtype("int32"): gdal.GDT_Int32,
        np.dtype("int16"): gdal.GDT_Int16,
        np.dtype("int8"): gdal.GDT_Int16,
        np.dtype("uint8"): gdal.GDT_Byte,
        np.dtype("uint16"): gdal.GDT_UInt16,
        np.dtype("uint32"): gdal.GDT_UInt32,
    }
    gdal_dt = dtype_map.get(var.dtype, gdal.GDT_Float64)

    md_arr = rg.CreateMDArray(
        var.name,
        dim_list,
        gdal.ExtendedDataType.Create(gdal_dt),
    )
    var_attrs: dict[str, Any] = {"mesh": mesh_name, "location": var.location}
    if var.units:
        var_attrs["units"] = var.units
    if var.standard_name:
        var_attrs["standard_name"] = var.standard_name
    if var.active is not None:
        # CF `ancillary_variables` points at the `<var>_active` companion carrying the mask, so
        # a third-party CF/UGRID reader can discover the link (the pyramids reader finds it by
        # name + role regardless). Written here, before the data, with the other attributes —
        # matching the xarray bridge and the documented on-disk contract (review L2).
        var_attrs["ancillary_variables"] = f"{var.name}{ACTIVE_MASK_SUFFIX}"
    # Attributes BEFORE the data; the order here is load-bearing. NetCDFBase refuses to define a
    # fill value once a variable holds data ("NetCDFBase: Attempt to define fill value when data
    # already exists"), and `write_attributes_to_md_array` swallows the failure as a DEBUG
    # log -- so writing the data first silently dropped every `_FillValue`, and a `-999`
    # sentinel read back as ordinary data.
    write_attributes_to_md_array(md_arr, var_attrs)
    if var.nodata is not None:
        # `_FillValue` has to carry the VARIABLE's type, which is why it does not go through
        # the shared attribute writer: that types every Python float as Float64, and netCDF
        # rejects a type mismatch. Measured on a -999 fill written as Float64: a Float64
        # variable kept it, Float32 and Int32 lost it entirely, and Int16 read back 0.0 -- a
        # wrong value the data could legitimately hold, which is worse than losing it.
        fill_attr = md_arr.CreateAttribute("_FillValue", [], md_arr.GetDataType())
        fill_attr.Write(var.nodata)
    md_arr.Write(var.data)

    if var.active is not None:
        _write_active_mask(rg, var, mesh_name, dims)


def _write_active_mask(
    rg: gdal.Group,
    var: MeshVariable,
    mesh_name: str,
    dims: dict[str, Any],
) -> None:
    """Write a variable's active (wet/dry) mask as an ``<var>_active`` companion (issue #1331).

    The mask is a boolean, element-indexed array — optionally with a leading time axis. It is
    stored as an ``Int8`` companion carrying ``{ACTIVE_MASK_ATTR: ACTIVE_MASK_ROLE}`` and the
    name of the variable it masks, and the main variable gains a CF ``ancillary_variables``
    attribute pointing at it, so the reader re-attaches it without guessing. It deliberately
    carries **no** ``location`` attribute, so the topology parser does not mistake it for a data
    variable.

    Args:
        rg: GDAL root group.
        var: The variable whose ``active`` mask is written (``var.active`` is not ``None``).
        mesh_name: Name of the mesh topology variable.
        dims: Dimension registry; the element (and ``time``) dim were added when the data was
            written, and the mask is built from them so it lines up with the data.
    """
    mask = np.asarray(var.active)
    # A per-step mask spans (time, element); a static one just the element axis. Reuse the
    # data array's dims: the element dim is its last, and the time dim its first when present.
    loc_dim_name = f"{mesh_name}_n{var.location.capitalize()}s"
    element_dim = dims[loc_dim_name]
    if var.active_has_time and var.has_time and "time" in dims:
        mask_dims = [dims["time"], element_dim]
    else:
        mask_dims = [element_dim]
    mask_name = f"{var.name}{ACTIVE_MASK_SUFFIX}"
    mask_arr = rg.CreateMDArray(
        mask_name,
        mask_dims,
        gdal.ExtendedDataType.Create(gdal.GDT_Int8),
    )
    # Deliberately no `location` or `mesh` attribute: the topology parser collects a data
    # variable by those, and this companion must not be mistaken for one. It is found by its
    # `pyramids_role` and re-attached to the variable named in `ancillary_for`.
    write_attributes_to_md_array(
        mask_arr,
        {
            ACTIVE_MASK_ATTR: ACTIVE_MASK_ROLE,
            ACTIVE_MASK_PARENT_ATTR: var.name,
        },
    )
    mask_arr.Write(mask.astype(np.int8))


def write_volume_topology(
    rg: gdal.Group,
    mesh_name: str,
    volume_topology: VolumeTopology,
    dims: dict[str, Any],
) -> None:
    """Write a ragged :class:`VolumeTopology` to the root group (issue #1330).

    Creates the flat ``volume`` dimension and the CSR arrays (``layer_count`` per face,
    ``volume_offset`` with ``n_face + 1`` entries) plus the optional per-volume / per-interface
    vertical coordinates, each tagged with a ``pyramids_role`` so :func:`parse_volume_topology`
    rebuilds the object. Registers ``{mesh_name}_nVolumes`` in ``dims`` so a
    ``location="volume"`` data variable written afterwards shares it.

    Args:
        rg: GDAL root group (the mesh topology and its ``nFaces`` dim are already written).
        mesh_name: Name of the mesh topology variable.
        volume_topology: The topology to write.
        dims: Dimension registry, updated in place.
    """
    n_face = volume_topology.n_face
    n_volume = volume_topology.n_volume
    face_dim_name = f"{mesh_name}_nFaces"
    face_dim = dims.get(face_dim_name) or rg.CreateDimension(
        face_dim_name, None, None, n_face
    )
    dims[face_dim_name] = face_dim
    face_plus_one = rg.CreateDimension(
        f"{mesh_name}_nFacesPlusOne", None, None, n_face + 1
    )
    volume_dim = rg.CreateDimension(f"{mesh_name}_nVolumes", None, None, n_volume)
    dims[f"{mesh_name}_nVolumes"] = volume_dim

    # Int64, not Int32: n_volume / the CSR offsets can in principle exceed 2^31-1 on a very
    # large mesh, and a silent int32 truncation on write would corrupt the topology (review L2).
    count_arr = rg.CreateMDArray(
        f"{mesh_name}_layer_count",
        [face_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Int64),
    )
    write_attributes_to_md_array(
        count_arr, {PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_LAYER_COUNT}
    )
    count_arr.Write(np.asarray(volume_topology.layer_count, dtype=np.int64))

    offset_arr = rg.CreateMDArray(
        f"{mesh_name}_volume_offset",
        [face_plus_one],
        gdal.ExtendedDataType.Create(gdal.GDT_Int64),
    )
    write_attributes_to_md_array(
        offset_arr, {PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_VOLUME_OFFSET}
    )
    offset_arr.Write(np.asarray(volume_topology.volume_offset, dtype=np.int64))

    if volume_topology.layer_z is not None:
        z_arr = rg.CreateMDArray(
            f"{mesh_name}_layer_z",
            [volume_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        write_attributes_to_md_array(z_arr, {PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_LAYER_Z})
        z_arr.Write(np.asarray(volume_topology.layer_z, dtype=np.float64))

    if volume_topology.interface_z is not None:
        iface_dim = rg.CreateDimension(
            f"{mesh_name}_nInterfaces", None, None, n_volume + n_face
        )
        iface_arr = rg.CreateMDArray(
            f"{mesh_name}_interface_z",
            [iface_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        write_attributes_to_md_array(
            iface_arr, {PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_INTERFACE_Z}
        )
        iface_arr.Write(np.asarray(volume_topology.interface_z, dtype=np.float64))


def write_layer_coordinate(
    rg: gdal.Group,
    mesh_name: str,
    coordinate: LayerCoordinate,
    dims: dict[str, Any],
) -> None:
    """Write a uniform-layer mesh's vertical coordinate to the root group (issue #1743).

    The write counterpart of :func:`parse_layer_coordinate`, so ``read -> to_file -> read``
    keeps the coordinate instead of returning a file that still declares N layers with no way
    to tell what depths they are. Emits a 1-D array over a ``{mesh_name}_nLayers`` dimension,
    named from :attr:`LayerCoordinate.name` when the source file supplied one -- which keeps a
    D-Flow FM round trip byte-recognisable (``mesh2d_layer_sigma``) -- and
    ``{mesh_name}_layer_coordinate`` otherwise, so :func:`parse_layer_coordinate`'s per-mesh
    scoping finds it again.

    The dimension is the writer's own, not the one the layered data variables sit on (a file read
    from D-Flow FM keeps its ``nmesh2d_layer`` for those), because a mesh-qualified name is what
    the per-mesh scoping needs. Nothing re-attaches the two: :func:`parse_layer_coordinate`
    matches on the CF ``standard_name``, not on a shared dimension.

    ``units`` is written as an attribute. GDAL's netCDF driver promotes it to the array's
    first-class unit, which is where the parser reads it from.

    Args:
        rg: GDAL root group to write into.
        mesh_name: Name of the mesh topology the coordinate belongs to.
        coordinate: The vertical coordinate to serialise.
        dims: Dimension map from the topology writer; the layer dimension is added to it so a
            later writer can reuse it.
    """
    # Already a 1-D float64 ndarray: `LayerCoordinate.__post_init__` coerces on build.
    values = coordinate.values
    dim_name = f"{mesh_name}_nLayers"
    layer_dim = _get_or_create_dimension(rg, dim_name, int(values.size))
    dims[dim_name] = layer_dim
    name = coordinate.name or f"{mesh_name}_layer_coordinate"
    arr = rg.CreateMDArray(
        name, [layer_dim], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    )
    arr.Write(np.ascontiguousarray(values))
    attrs: dict[str, Any] = {}
    if coordinate.standard_name is not None:
        attrs["standard_name"] = coordinate.standard_name
    if coordinate.units is not None:
        attrs["units"] = coordinate.units
    if coordinate.positive is not None:
        attrs["positive"] = coordinate.positive
    if attrs:
        write_attributes_to_md_array(arr, attrs)


def _owned_by_mesh(var_name: str, dim_name: str, mesh_name: str) -> bool:
    """Whether a coordinate array belongs to the named mesh topology.

    D-Flow FM qualifies both halves with the mesh name -- ``mesh2d_layer_sigma`` over the
    ``nmesh2d_layer`` dimension -- which is what lets a multi-topology file be read one mesh at
    a time. Both tests use the ``<mesh>_`` prefix form rather than a bare substring, so a mesh
    called ``mesh`` does not claim ``mesh2d``'s coordinate (issue #1743).

    Args:
        var_name: The candidate array's name.
        dim_name: The name of the candidate's single dimension.
        mesh_name: The mesh topology to test ownership against.

    Returns:
        bool: ``True`` when either the array or its dimension is qualified by ``mesh_name``.
    """
    prefix = f"{mesh_name}_"
    return var_name.startswith(prefix) or prefix in dim_name


def _layer_coordinate_candidate(
    arr: gdal.MDArray, name: str
) -> tuple[LayerCoordinate, str] | None:
    """Build a layer-coordinate candidate from a 1-D array, or ``None`` if it is not one.

    Args:
        arr: The opened array, already known to have exactly one dimension.
        name: Its name in the root group, kept as the coordinate's source name.

    Returns:
        tuple | None: The candidate and the name of its dimension, or ``None`` when the array
        declares no CF vertical ``standard_name``.
    """
    attrs = _read_attributes(arr)
    standard_name = attrs.get("standard_name")
    if standard_name not in LAYER_COORDINATE_STANDARD_NAMES:
        return None
    # GDAL's netCDF driver maps the CF `units` attribute onto the array's first-class unit, so
    # it is absent from the attribute map; fall back to the attribute for a driver that does
    # expose it there. An empty unit means "unset", not "the empty string".
    attr_units = attrs.get("units")
    unit = arr.GetUnit() or (attr_units if isinstance(attr_units, str) else None)
    positive = attrs.get("positive")
    coordinate = LayerCoordinate(
        values=np.asarray(read_unpacked(arr)),
        # It matched a member of the tuple of names above, so it is a `str`.
        standard_name=str(standard_name),
        units=unit or None,
        positive=positive if isinstance(positive, str) else None,
        name=name,
    )
    return coordinate, arr.GetDimensions()[0].GetName()


def _layer_coordinate_candidates(
    rg: gdal.Group,
    element_dims: Collection[str],
    data_variables: Collection[str],
) -> list[tuple[LayerCoordinate, str]]:
    """Every array in the root group that could be a layer coordinate, with its dimension.

    Separated from :func:`parse_layer_coordinate` so finding the candidates and choosing
    between them stay independently readable (SonarCloud python:S3776).

    Args:
        rg: GDAL root group.
        element_dims: Dimension names belonging to the mesh's elements; a candidate on one of
            those describes elements, not layers.
        data_variables: Names read as mesh data; such a candidate is a result field.

    Returns:
        list: ``(coordinate, dimension name)`` pairs, in file order.
    """
    candidates = []
    for name in rg.GetMDArrayNames() or []:
        arr = open_mdarray(rg, name)
        if arr is None or len(arr.GetDimensions()) != 1:
            continue
        if name in data_variables or arr.GetDimensions()[0].GetName() in element_dims:
            continue
        candidate = _layer_coordinate_candidate(arr, name)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def parse_layer_coordinate(
    rg: gdal.Group,
    mesh_name: str,
    known_mesh_names: Sequence[str] = (),
    *,
    element_dims: Collection[str] = (),
    data_variables: Collection[str] = (),
) -> LayerCoordinate | None:
    """Read a mesh's vertical layer coordinate from the root group, or ``None`` (#1743).

    Scans the root group for a one-dimensional array whose CF ``standard_name`` is one of
    :data:`~pyramids.netcdf.ugrid.models.LAYER_COORDINATE_STANDARD_NAMES` --
    any CF vertical ``standard_name`` the project recognises -- and rebuilds it as a
    :class:`~pyramids.netcdf.ugrid.models.LayerCoordinate` with the metadata needed to
    interpret it (``units`` and the ``positive`` sense).

    The coordinate is matched on its ``standard_name`` rather than a reserved variable name,
    because this reads *foreign* files: D-Flow FM names it ``mesh2d_layer_sigma``, another code
    names it something else, and only the CF attribute is portable.

    Scoping, in order:

    1. A candidate qualified by ``mesh_name`` (see :func:`_owned_by_mesh`) wins, so a
       multi-topology file gives each mesh its own coordinate rather than the file's first.
    2. Failing that, an **unqualified** candidate wins -- a single-topology file, or a code
       that does not put the mesh name in either the variable or the dimension.
    3. If every candidate is qualified by one of the file's *other* meshes, the answer is
       ``None``: inheriting a neighbour's vertical coordinate would be worse than having none.

    Within a step, the **shortest** candidate wins: a 3-D file often declares the layer
    interfaces as well as the centres, under the same ``standard_name`` and one value longer,
    and the centres are what the layered results sit on. Ties keep the first in file order.

    A CF vertical ``standard_name`` on a 1-D array is NOT sufficient on its own: a mesh's
    per-node bed level (``mesh2d_node_z``, ``standard_name: altitude``) is also a 1-D vertical
    array, and claiming it would attach a node-length "coordinate" to the layer axis. Either of
    two further tests rejects a candidate -- it sits on one of the mesh's element dimensions, or
    it is itself a data variable.

    Args:
        rg: GDAL root group.
        mesh_name: The mesh topology the coordinate is being read for.
        known_mesh_names: Every mesh topology the file declares, so a candidate owned by
            another one can be told apart from an unqualified one. Defaults to empty, which
            treats any unowned candidate as unqualified -- right for a single-topology file.
        element_dims: Names of the mesh's element dimensions (node / face / edge / volume). A
            candidate sitting on one of those describes elements, not layers.
        data_variables: Names of the variables read as mesh data. A candidate that is one of
            them is a result field, not a coordinate.

    Returns:
        LayerCoordinate | None: The parsed coordinate, or ``None`` when the file carries none
        for this mesh.
    """
    candidates = _layer_coordinate_candidates(rg, element_dims, data_variables)
    owned = [
        coord
        for coord, dim_name in candidates
        if _owned_by_mesh(coord.name or "", dim_name, mesh_name)
    ]
    foreign = [name for name in known_mesh_names if name != mesh_name]
    unqualified = [
        coord
        for coord, dim_name in candidates
        if not any(
            _owned_by_mesh(coord.name or "", dim_name, other) for other in foreign
        )
    ]
    # One return, per the project's single-return rule: choose the pool first, then the
    # shortest candidate in it. An empty pool -- no candidates at all, or every one owned by
    # another mesh -- answers None.
    pool = owned or unqualified
    return min(pool, key=lambda coord: coord.n_layer) if pool else None


def parse_volume_topology(rg: gdal.Group, mesh_name: str) -> VolumeTopology | None:
    """Rebuild a ragged :class:`VolumeTopology` from the root group, or ``None`` when absent.

    The read counterpart of :func:`write_volume_topology`: it opens the ``layer_count`` and
    ``volume_offset`` arrays (the two required ones) by their conventional names, confirms each
    carries the ``pyramids_role`` the writer stamped, then reads them plus the optional vertical
    coordinates and reconstructs the value object. Checking the role — as the active-mask reader
    does — means a data variable that merely *collides* with a reserved name (``<mesh>_layer_count``)
    but lacks the role is not mistaken for the topology. A file with no such arrays — a 2-D or
    uniform-layer mesh — yields ``None``, leaving the dense-layer path in force.

    Args:
        rg: GDAL root group.
        mesh_name: Name of the mesh topology variable the arrays belong to.

    Returns:
        VolumeTopology | None: The parsed topology, or ``None`` when the file carries none.
    """

    def _role_array(suffix: str, role: str) -> gdal.MDArray | None:
        arr = open_mdarray(rg, f"{mesh_name}_{suffix}")
        if arr is None or _read_attributes(arr).get(PYRAMIDS_ROLE_ATTR) != role:
            return None
        return arr

    count_arr = _role_array("layer_count", VOLUME_ROLE_LAYER_COUNT)
    offset_arr = _role_array("volume_offset", VOLUME_ROLE_VOLUME_OFFSET)
    if count_arr is None or offset_arr is None:
        return None
    layer_z_arr = _role_array("layer_z", VOLUME_ROLE_LAYER_Z)
    interface_z_arr = _role_array("interface_z", VOLUME_ROLE_INTERFACE_Z)
    return VolumeTopology(
        layer_count=np.asarray(count_arr.ReadAsArray()),
        volume_offset=np.asarray(offset_arr.ReadAsArray()),
        layer_z=None if layer_z_arr is None else np.asarray(layer_z_arr.ReadAsArray()),
        interface_z=(
            None
            if interface_z_arr is None
            else np.asarray(interface_z_arr.ReadAsArray())
        ),
    )
