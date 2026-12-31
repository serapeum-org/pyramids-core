"""Standalone xarray / Zarr / dask interop for UGRID meshes.

Pure functions that translate between a :class:`~pyramids.netcdf.ugrid.mesh.Mesh2d` plus a
``{name: MeshVariable}`` mapping and the UGRID-CF encoding carried by an ``xarray.Dataset`` --
the in-memory mirror of the on-disk encoding written by
:mod:`pyramids.netcdf.ugrid.io`. Keeping these functions mesh/variable-shaped (never a
``MeshDataset``) keeps the module free of the dataset import cycle; the ``MeshDataset`` facade
wraps the results.

``xarray``, ``zarr`` and ``dask`` are **optional** dependencies. None of them is imported at module
scope: every guarded import happens inside the function that needs it, through
:func:`pyramids.base._optional_deps.import_xarray` / :func:`~pyramids.base._optional_deps.require_optional` /
:func:`~pyramids.base._optional_deps.import_dask`, mirroring ``NetCDFBase.to_xarray``. A missing package raises
:class:`pyramids.errors.OptionalPackageDoesNotExist`.

The one encoding trap -- the connectivity ``start_index`` / ``_FillValue`` round-trip -- is handled
by :func:`_connectivity_to_disk` / :func:`_connectivity_from_disk`, which mirror the write-side
reverse mapping in :func:`pyramids.netcdf.ugrid.io._write_connectivity_array` and the read-side
normalisation in :meth:`pyramids.netcdf.ugrid.connectivity.Connectivity._from_gdal_array`. The
internal 0-indexed / ``-1``-fill arrays are never emitted to xarray.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from typing import Any

import numpy as np
from pyproj import CRS as PyProjCRS

from pyramids.base._compute_backend import require_compute_backend
from pyramids.base._optional_deps import (
    _XARRAY_HINT,
    import_dask,
    import_xarray,
    lazy_backend_hint,
    require_optional,
)
from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.io import (
    _crs_wkt_from_grid_mapping_attrs,
    declared_crs_wkt,
    element_dimensions,
)
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.models import (
    ACTIVE_MASK_ATTR,
    ACTIVE_MASK_PARENT_ATTR,
    ACTIVE_MASK_ROLE,
    ACTIVE_MASK_SUFFIX,
    DEFAULT_MESH_NAME,
    PYRAMIDS_ROLE_ATTR,
    UGRID_CONVENTIONS,
    VOLUME_ROLE_INTERFACE_Z,
    VOLUME_ROLE_LAYER_COUNT,
    VOLUME_ROLE_LAYER_Z,
    VOLUME_ROLE_VOLUME_OFFSET,
    MeshVariable,
    VolumeTopology,
    _default_dimensions,
    _location_dim,
    order_from_names,
)

__all__ = [
    "to_xarray",
    "from_xarray",
    "to_zarr",
    "from_zarr",
    "chunked_variables",
]

#: File fill value stamped into connectivity arrays on disk / in the exported dataset. Matches
#: :func:`pyramids.netcdf.ugrid.io._write_connectivity_array`.
_FILE_FILL = -999

#: CF conventions string stamped on the exported dataset, matching the file writer.
_CONVENTIONS = UGRID_CONVENTIONS

_ZARR_HINT = lazy_backend_hint("Zarr IO requires the optional 'zarr' dependency.")
_DASK_HINT = lazy_backend_hint(
    "A chunked mesh read requires the optional 'dask' dependency."
)


def _connectivity_to_disk(conn: Connectivity) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode a connectivity array back to the on-disk UGRID convention.

    Reverses the internal 0-indexed / ``-1``-fill representation to the array's original
    ``start_index`` and the file ``_FillValue``, so a reader (xugrid or any UGRID consumer) sees the
    topology it expects. This is the single most error-prone step of the export; it reuses the exact
    reverse mapping of :func:`pyramids.netcdf.ugrid.io._write_connectivity_array`.

    Args:
        conn: The connectivity wrapper, 0-indexed internally with ``-1`` fill.

    Returns:
        A ``(array, attrs)`` pair: the re-indexed integer array and the UGRID attributes
        (``cf_role`` / ``start_index`` / ``_FillValue``) to stamp on the exported variable.
    """
    out_data = conn.data.astype(np.int64)
    out_data[out_data == conn.fill_value] = _FILE_FILL
    if conn.original_start_index != 0:
        valid = out_data != _FILE_FILL
        out_data[valid] += conn.original_start_index
    attrs = {
        "cf_role": conn.cf_role,
        "start_index": conn.original_start_index,
        "_FillValue": _FILE_FILL,
    }
    return out_data, attrs


def _connectivity_from_disk(
    raw_data: np.ndarray, attrs: dict[str, Any], cf_role: str
) -> Connectivity:
    """Decode an on-disk connectivity array to the internal 0-indexed / ``-1``-fill form.

    The inverse of :func:`_connectivity_to_disk`, mirroring
    :meth:`pyramids.netcdf.ugrid.connectivity.Connectivity._from_gdal_array`: subtract the
    ``start_index`` from the valid entries and remap the file ``_FillValue`` to ``-1``.

    Args:
        raw_data: The connectivity array as stored (original start index + file fill), or
            as xarray/zarr's default CF decoding (``mask_and_scale=True``) hands it back:
            upcast to float with fill cells replaced by ``NaN`` and the ``_FillValue``
            attribute moved out of ``attrs`` into the variable's ``encoding``.
        attrs: The variable's attributes, read for ``start_index`` / ``_FillValue``.
        cf_role: The UGRID ``cf_role`` to tag the connectivity with.

    Returns:
        A :class:`Connectivity` with 0-indexed data and ``-1`` fill.
    """
    start_index = int(attrs.get("start_index", 0))
    # When CF decoding has already consumed `_FillValue` (moving it from `attrs` into
    # `.encoding`), `attrs.get("_FillValue")` is None and `raw_fill` falls back to this
    # module's own on-disk sentinel. In that case `raw_fill`'s exact value only matters as a
    # cast-safe placeholder below -- correctness for those cells comes from `nan_mask`, not
    # from this comparison -- so this fallback cannot recover a *different* non-default fill
    # value from a foreign (non-pyramids-written) file once CF decoding has stripped it out.
    # A foreign file can also declare `_FillValue: NaN` directly in `attrs` (valid CF for a
    # float-typed variable, e.g. opened with `mask_and_scale=False`) -- `int(NaN)` raises, so
    # that case falls back the same way rather than crashing; `nan_mask` still recognizes those
    # cells regardless of what `raw_fill` resolves to.
    raw_fill = attrs.get("_FillValue")
    if raw_fill is None or (isinstance(raw_fill, float) and np.isnan(raw_fill)):
        raw_fill = _FILE_FILL
    else:
        raw_fill = int(raw_fill)

    raw_array = np.asarray(raw_data)
    nan_mask = (
        np.isnan(raw_array) if np.issubdtype(raw_array.dtype, np.floating) else None
    )
    if nan_mask is not None and nan_mask.any():
        # CF decoding already consumed the on-disk fill sentinel and replaced those cells
        # with NaN, so there is no longer an integer value to compare against. Substitute
        # the sentinel back in before casting -- otherwise the cast is undefined (warns,
        # and produces platform-dependent garbage instead of a sentinel the mask below
        # would recognize).
        raw_array = raw_array.copy()
        raw_array[nan_mask] = raw_fill

    data = raw_array.astype(np.intp)
    mask = data == raw_fill
    if nan_mask is not None:
        mask = mask | nan_mask
    if start_index != 0:
        data[~mask] -= start_index
    data[mask] = -1
    return Connectivity(
        data=data,
        fill_value=-1,
        cf_role=cf_role,
        original_start_index=start_index,
    )


def _variable_dims(var: MeshVariable, mesh_name: str) -> tuple[str, ...]:
    """Resolve the xarray dimension names for a mesh data variable.

    Prefers the variable's own ``dimensions`` when they match its rank (file-read variables carry
    them), so a round trip preserves the exact dimension names -- and therefore
    :attr:`MeshVariable.time_axis_index` / :attr:`~MeshVariable.has_time`. Otherwise it takes
    the names :func:`~pyramids.netcdf.ugrid.models._default_dimensions` gives an array-built one.

    Args:
        var: The mesh variable to name dimensions for.
        mesh_name: Name of the mesh topology variable.

    Returns:
        One dimension name per axis of ``var.data``.
    """
    data = var.data
    ndim = 0 if data is None else data.ndim
    if var.dimensions and len(var.dimensions) == ndim:
        result = tuple(var.dimensions)
    else:
        result = _default_dimensions(var.name, var.location, mesh_name, ndim)
    return result


def _build_data_array(xr: Any, var: MeshVariable, mesh_name: str) -> Any:
    """Build the exported ``xarray.DataArray`` for one mesh data variable.

    Args:
        xr: The imported :mod:`xarray` module.
        var: The mesh variable to export.
        mesh_name: Name of the mesh topology variable.

    Returns:
        An ``xarray.DataArray`` carrying the values, UGRID ``mesh`` / ``location`` attributes, and the
        variable's ``units`` / ``standard_name`` / ``_FillValue`` where set.
    """
    attrs: dict[str, Any] = {
        # Name the topology actually being written, not the one the variable happens to
        # remember: exporting under a different `mesh_name` otherwise left every data
        # variable pointing at a topology the file does not contain, and a reader then
        # skipped them all as belonging to another mesh.
        "mesh": mesh_name,
        "location": var.location,
    }
    if var.units:
        attrs["units"] = var.units
    if var.standard_name:
        attrs["standard_name"] = var.standard_name
    if var.nodata is not None:
        attrs["_FillValue"] = var.nodata
    if var.active is not None:
        # CF `ancillary_variables` points at the `<var>_active` companion carrying the mask.
        attrs["ancillary_variables"] = f"{var.name}{ACTIVE_MASK_SUFFIX}"
    return xr.DataArray(
        np.asarray(var.data),
        dims=_variable_dims(var, mesh_name),
        attrs=attrs,
    )


def _topology_attrs(mesh: Mesh2d, mesh_name: str) -> dict[str, Any]:
    """Assemble the CF UGRID attributes for the dummy ``mesh_topology`` variable.

    Mirrors the topology attribute set written by
    :func:`pyramids.netcdf.ugrid.io.write_ugrid_topology`.

    Args:
        mesh: The mesh being exported.
        mesh_name: Name of the mesh topology variable.

    Returns:
        The ``cf_role`` / ``topology_dimension`` / coordinate / connectivity attributes.
    """
    attrs: dict[str, Any] = {
        "cf_role": "mesh_topology",
        "topology_dimension": 2,
        "node_coordinates": f"{mesh_name}_node_x {mesh_name}_node_y",
        "face_node_connectivity": f"{mesh_name}_face_nodes",
    }
    if mesh.edge_node_connectivity is not None:
        attrs["edge_node_connectivity"] = f"{mesh_name}_edge_nodes"
    if mesh.has_face_coords:
        attrs["face_coordinates"] = f"{mesh_name}_face_x {mesh_name}_face_y"
    return attrs


def to_xarray(
    mesh: Mesh2d,
    data_variables: dict[str, MeshVariable],
    mesh_name: str = DEFAULT_MESH_NAME,
    crs_wkt: str | None = None,
    volume_topology: VolumeTopology | None = None,
) -> Any:
    """Encode a mesh and its variables as a UGRID-CF ``xarray.Dataset``.

    Produces a plain ``xarray.Dataset`` carrying the mesh topology the UGRID convention defines -- a
    dummy ``mesh_topology`` variable, the node coordinates, the ``face_node_connectivity`` (with its
    ``start_index`` and file ``_FillValue`` restored to the on-disk convention), optional
    edge connectivity and face-centre coordinates, a CRS grid-mapping variable, and each data variable
    on its ``location`` dimension with ``mesh`` / ``location`` attributes. The result is readable by
    ecosystem tools such as ``xugrid.MeshDataset.from_dataset`` and round-trips losslessly through
    :func:`from_xarray`.

    ``xarray`` is optional; it is imported through
    :func:`pyramids.base._optional_deps.import_xarray` inside this function -- never at module scope.

    Args:
        mesh: The mesh topology to export.
        data_variables: Mapping of variable name to :class:`MeshVariable`.
        mesh_name: Name for the exported topology variable. Defaults to ``"mesh2d"``.
        crs_wkt: WKT of the CRS to encode in the grid-mapping variable. ``None`` exports no
            grid mapping, so the result carries no georeferencing. Defaults to ``None``.

    Returns:
        xarray.Dataset: The UGRID-CF encoded dataset.

    Raises:
        pyramids.errors.OptionalPackageDoesNotExist: ``xarray`` is not installed.
    """
    xr = import_xarray(_XARRAY_HINT.format(func="MeshDataset.interop.to_xarray"))

    data_vars: dict[str, Any] = {}

    # The dummy topology and grid-mapping variables carry a length-1 dimension rather than
    # being true 0-d scalars. GDAL's multidimensional reader does not expose a dimensionless
    # variable as an array, so writing this dataset to NetCDFBase and reading it back -- with
    # `read_file`, or with any other GDAL-based UGRID reader -- found no topology variable at
    # all and reported the file as not being UGRID. pyramids' own writer uses the same
    # size-1 encoding.
    scalar_dim = f"{mesh_name}_scalar"
    data_vars[mesh_name] = xr.DataArray(
        np.array([0], dtype=np.int32),
        dims=(scalar_dim,),
        attrs=_topology_attrs(mesh, mesh_name),
    )

    data_vars[f"{mesh_name}_node_x"] = xr.DataArray(
        np.asarray(mesh.node_x, dtype=np.float64),
        dims=(f"{mesh_name}_nNodes",),
        attrs={
            "standard_name": "projection_x_coordinate",
            "long_name": "node x-coordinate",
        },
    )
    data_vars[f"{mesh_name}_node_y"] = xr.DataArray(
        np.asarray(mesh.node_y, dtype=np.float64),
        dims=(f"{mesh_name}_nNodes",),
        attrs={
            "standard_name": "projection_y_coordinate",
            "long_name": "node y-coordinate",
        },
    )

    fnc_data, fnc_attrs = _connectivity_to_disk(mesh.face_node_connectivity)
    data_vars[f"{mesh_name}_face_nodes"] = xr.DataArray(
        fnc_data,
        dims=(f"{mesh_name}_nFaces", f"{mesh_name}_nMaxFaceNodes"),
        attrs=fnc_attrs,
    )

    if mesh.edge_node_connectivity is not None:
        enc_data, enc_attrs = _connectivity_to_disk(mesh.edge_node_connectivity)
        data_vars[f"{mesh_name}_edge_nodes"] = xr.DataArray(
            enc_data,
            # "Two" is left un-namespaced on purpose: it is the conventional UGRID-CF name
            # for the edge-pair axis, and the ecosystem readers this export targets look for
            # it. Unlike the element dimensions it carries no mesh-specific length -- it is
            # always 2 -- so two meshes in one file share the name without conflicting.
            dims=(f"{mesh_name}_nEdges", "Two"),
            attrs=enc_attrs,
        )

    if mesh.has_face_coords:
        data_vars[f"{mesh_name}_face_x"] = xr.DataArray(
            np.asarray(mesh.face_x, dtype=np.float64), dims=(f"{mesh_name}_nFaces",)
        )
        data_vars[f"{mesh_name}_face_y"] = xr.DataArray(
            np.asarray(mesh.face_y, dtype=np.float64), dims=(f"{mesh_name}_nFaces",)
        )

    # The caller's WKT wins: a MeshDataset keeps its CRS on the dataset (from_arrays stores an
    # epsg there), not on the Mesh2d, so relying on the mesh alone silently dropped the CRS from
    # every export. Fall back to the mesh's own CRS for a bare-Mesh2d caller.
    exported_wkt = crs_wkt if crs_wkt is not None else _mesh_crs_wkt(mesh)
    if exported_wkt is not None:
        data_vars["crs"] = xr.DataArray(
            np.array([0], dtype=np.int32),
            dims=(scalar_dim,),
            attrs={"crs_wkt": exported_wkt, "spatial_ref": exported_wkt},
        )

    for name, var in data_variables.items():
        if var.data is None:
            continue
        data_vars[name] = _build_data_array(xr, var, mesh_name)
        if var.active is not None:
            # The active (wet/dry) mask as an `<var>_active` companion, the xarray counterpart
            # of the NetCDFBase companion (issue #1331). The data variable above points at it via
            # its `ancillary_variables` attribute (set in `_build_data_array`).
            data_vars[f"{name}{ACTIVE_MASK_SUFFIX}"] = _active_mask_data_array(
                xr, var, mesh_name
            )

    if volume_topology is not None:
        _add_volume_topology_vars(xr, data_vars, volume_topology, mesh_name)

    return xr.Dataset(data_vars=data_vars, attrs={"Conventions": _CONVENTIONS})


def _active_mask_data_array(xr: Any, var: MeshVariable, mesh_name: str) -> Any:
    """Build the ``<var>_active`` companion DataArray for a variable's active mask (issue #1331).

    Carries the mask as ``int8`` with the active-mask role and the name of the variable it
    masks, on the element dimension (and a leading ``time`` dimension for a per-step mask), so
    :func:`from_xarray` re-attaches it.
    """
    mask = var._mask_by_step()
    elem_dim = _location_dim(mesh_name, var.location)
    dims = ("time", elem_dim) if var.active_has_time and var.has_time else (elem_dim,)
    return xr.DataArray(
        mask.astype(np.int8),
        dims=dims,
        attrs={ACTIVE_MASK_ATTR: ACTIVE_MASK_ROLE, ACTIVE_MASK_PARENT_ATTR: var.name},
    )


def _add_volume_topology_vars(
    xr: Any,
    data_vars: dict[str, Any],
    volume_topology: VolumeTopology,
    mesh_name: str,
) -> None:
    """Add the ragged volume-topology arrays to an export (issue #1330).

    Writes ``layer_count`` / ``volume_offset`` and the optional vertical coordinates, each
    tagged with its ``pyramids_role`` so :func:`volume_topology_from_xarray` rebuilds the
    object. Mutates ``data_vars`` in place.
    """
    # int64, not int32: the CSR offsets / n_volume can exceed 2^31-1 on a very large mesh, and
    # a silent truncation on export would corrupt the topology (review L2).
    data_vars[f"{mesh_name}_layer_count"] = xr.DataArray(
        np.asarray(volume_topology.layer_count, dtype=np.int64),
        dims=(f"{mesh_name}_nFaces",),
        attrs={PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_LAYER_COUNT},
    )
    data_vars[f"{mesh_name}_volume_offset"] = xr.DataArray(
        np.asarray(volume_topology.volume_offset, dtype=np.int64),
        dims=(f"{mesh_name}_nFacesPlusOne",),
        attrs={PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_VOLUME_OFFSET},
    )
    if volume_topology.layer_z is not None:
        data_vars[f"{mesh_name}_layer_z"] = xr.DataArray(
            np.asarray(volume_topology.layer_z, dtype=np.float64),
            dims=(f"{mesh_name}_nVolumes",),
            attrs={PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_LAYER_Z},
        )
    if volume_topology.interface_z is not None:
        data_vars[f"{mesh_name}_interface_z"] = xr.DataArray(
            np.asarray(volume_topology.interface_z, dtype=np.float64),
            dims=(f"{mesh_name}_nInterfaces",),
            attrs={PYRAMIDS_ROLE_ATTR: VOLUME_ROLE_INTERFACE_Z},
        )


def volume_topology_from_xarray(ds: Any) -> VolumeTopology | None:
    """Rebuild a ragged :class:`VolumeTopology` from an exported dataset, or ``None``.

    The inverse of :func:`_add_volume_topology_vars`: finds the ``layer_count`` /
    ``volume_offset`` arrays by their ``pyramids_role`` (the required pair) and the optional
    vertical coordinates — matched by role across the whole dataset, so no mesh name is needed —
    and reconstructs the object. ``None`` when the dataset carries no such arrays.
    """
    by_role: dict[str, Any] = {}
    for var in ds.variables.values():
        role = var.attrs.get(PYRAMIDS_ROLE_ATTR)
        if role in (
            VOLUME_ROLE_LAYER_COUNT,
            VOLUME_ROLE_VOLUME_OFFSET,
            VOLUME_ROLE_LAYER_Z,
            VOLUME_ROLE_INTERFACE_Z,
        ):
            by_role[role] = np.asarray(var.values)
    if (
        VOLUME_ROLE_LAYER_COUNT not in by_role
        or VOLUME_ROLE_VOLUME_OFFSET not in by_role
    ):
        return None
    return VolumeTopology(
        layer_count=by_role[VOLUME_ROLE_LAYER_COUNT],
        volume_offset=by_role[VOLUME_ROLE_VOLUME_OFFSET],
        layer_z=by_role.get(VOLUME_ROLE_LAYER_Z),
        interface_z=by_role.get(VOLUME_ROLE_INTERFACE_Z),
    )


def _mesh_crs_wkt(mesh: Mesh2d) -> str | None:
    """Return the mesh CRS as a WKT string, or ``None`` when it has none / cannot export.

    Args:
        mesh: The mesh whose CRS to serialise.

    Returns:
        The WKT string, or ``None``.
    """
    crs = mesh.crs
    result: str | None = None
    if crs is not None:
        try:
            result = crs.to_wkt() if hasattr(crs, "to_wkt") else str(crs)
        except Exception:  # nosec B110 - best-effort CRS export; falls back to no CRS
            result = None
    return result


def _topology_name(ds: Any) -> str:
    """Return the name of the ``mesh_topology`` variable in an exported dataset.

    Args:
        ds: The ``xarray.Dataset`` to scan.

    Returns:
        The topology variable name, defaulting to ``"mesh2d"`` when none is tagged.
    """
    for name, var in ds.variables.items():
        if var.attrs.get("cf_role") == "mesh_topology":
            return str(name)
    return DEFAULT_MESH_NAME


def _names_in(variable: Any, attribute: str) -> Any:
    """An attribute of a variable that names other variables.

    `decode_coords="all"` makes xarray keep `node_coordinates` and `grid_mapping` in the encoding of
    the variable instead of its attributes.

    Args:
        variable: The `xarray` variable.
        attribute: The attribute to read.

    Returns:
        Any: Its value, or `None` when the variable does not have it.
    """
    return variable.attrs.get(attribute, variable.encoding.get(attribute))


def _split_pair(value: Any) -> tuple[str | None, str | None]:
    """Split a UGRID ``"<x> <y>"`` coordinate-list attribute into its two variable names.

    Args:
        value: The attribute value (a space-separated pair, or anything else).

    Returns:
        ``(x_name, y_name)``, padding with ``None`` where a name is absent.
    """
    parts = value.split() if isinstance(value, str) else []
    x = parts[0] if len(parts) > 0 else None
    y = parts[1] if len(parts) > 1 else None
    return x, y


def _reconstruct_mesh(ds: Any, mesh_name: str) -> Mesh2d:
    """Rebuild a :class:`Mesh2d` from the topology variables of an exported dataset.

    Args:
        ds: The UGRID-CF ``xarray.Dataset``.
        mesh_name: Name of the topology variable.

    Returns:
        The reconstructed mesh.

    Raises:
        ValueError: The dataset carries no ``mesh_topology`` variable, so it is not a UGRID
            dataset — raised instead of letting the lookup surface a bare ``KeyError`` naming an
            internal variable the caller never chose.
        KeyError: A referenced coordinate / connectivity variable is absent.
    """
    if mesh_name not in ds.variables:
        carriers = [
            str(name)
            for name, var in ds.variables.items()
            if var.attrs.get("cf_role") == "mesh_topology"
        ]
        raise ValueError(
            "not a UGRID dataset: no variable carries cf_role='mesh_topology' "
            f"(looked for {mesh_name!r}; topology variables found: {carriers or 'none'}). "
            "A UGRID-CF dataset declares its topology on a dummy variable."
        )
    topo_attrs = ds[mesh_name].attrs
    node_x_var, node_y_var = _split_pair(_names_in(ds[mesh_name], "node_coordinates"))
    node_x = np.asarray(ds[node_x_var].values, dtype=np.float64)
    node_y = np.asarray(ds[node_y_var].values, dtype=np.float64)

    fnc_var = topo_attrs.get("face_node_connectivity", f"{mesh_name}_face_nodes")
    element_dims = read_element_dimensions(ds)
    fnc = _read_table(ds, fnc_var, "face_node_connectivity", element_dims.get("face"))

    enc = None
    enc_var = topo_attrs.get("edge_node_connectivity")
    if enc_var is not None and enc_var in ds.variables:
        enc = _read_table(
            ds, enc_var, "edge_node_connectivity", element_dims.get("edge")
        )

    face_x = face_y = None
    face_x_var, face_y_var = _split_pair(topo_attrs.get("face_coordinates"))
    if face_x_var in ds.variables and face_y_var in ds.variables:
        face_x = np.asarray(ds[face_x_var].values, dtype=np.float64)
        face_y = np.asarray(ds[face_y_var].values, dtype=np.float64)

    return Mesh2d(
        node_x=node_x,
        node_y=node_y,
        face_node_connectivity=fnc,
        edge_node_connectivity=enc,
        face_x=face_x,
        face_y=face_y,
        crs=_crs_from_dataset(ds),
    )


def read_element_dimensions(ds: Any) -> dict[str, str]:
    """The dimension that holds each kind of element, as :func:`element_dimensions` finds it.

    Args:
        ds: The UGRID-CF `xarray.Dataset`.

    Returns:
        dict[str, str]: The name for each location that has one.
    """
    topology = ds[_topology_name(ds)]
    arrays = {
        location: (
            _split_pair(_names_in(topology, f"{location}_coordinates")),
            _names_in(topology, f"{location}_node_connectivity"),
        )
        for location in ("node", "face", "edge")
    }
    return element_dimensions(
        topology.attrs,
        arrays,
        lambda name: ds[name].dims if name in ds.variables else (),
        set(ds.dims),
    )


def _in_standard_layout(array: Any, element_dimension: str | None) -> Any:
    """An `xarray.DataArray` laid out as `(time, ..., element)`, or as it is without that name."""
    order = order_from_names(array.dims, element_dimension)
    return array if order is None else array.transpose(*(array.dims[a] for a in order))


def _read_table(
    ds: Any, name: str, role: str, element_dimension: str | None
) -> Connectivity:
    """A connectivity table with one row per element, turned if it is stored the other way."""
    table = ds[name]
    if element_dimension in table.dims[1:]:
        table = table.transpose(element_dimension, ...)
    return _connectivity_from_disk(table.values, table.attrs, role)


def _crs_from_dataset(ds: Any) -> PyProjCRS | None:
    """The CRS a dataset declares, or `None` when it declares none that can be parsed.

    Args:
        ds: The `xarray.Dataset` to read.

    Returns:
        pyproj.CRS | None: The CRS of the WKT that :func:`read_crs_wkt` finds.
    """
    result = None
    wkt = read_crs_wkt(ds)
    if wkt is not None:
        with suppress(Exception):
            result = PyProjCRS.from_wkt(wkt)
    return result


def from_xarray(ds: Any) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Reconstruct a mesh and its variables from a UGRID-CF `xarray.Dataset`.

    The inverse of :func:`to_xarray`: reads the `mesh_topology` variable, the node coordinates, the
    connectivity arrays (normalising `start_index` / `_FillValue` back to the internal
    0-indexed / `-1`-fill form), and every data variable (a variable carrying a `location`
    attribute). Round-tripping `to_xarray` then `from_xarray` reproduces the same nodes, faces and
    values. Every variable is laid out as `(time, ..., element)`, as :meth:`MeshDataset.read_file` does.

    `xarray` is optional; it is imported inside this function, never at module scope.

    Args:
        ds: A UGRID-CF `xarray.Dataset`, e.g. one produced by :func:`to_xarray`.

    Returns:
        A `(mesh, data_variables)` tuple -- a :class:`Mesh2d` and a `{name: MeshVariable}` mapping.

    Raises:
        pyramids.errors.OptionalPackageDoesNotExist: `xarray` is not installed.
        TypeError: `ds` is not an `xarray.Dataset`.
    """
    xr = import_xarray(_XARRAY_HINT.format(func="MeshDataset.from_xarray"))
    if not isinstance(ds, xr.Dataset):
        raise TypeError(f"Expected xarray.Dataset, got {type(ds).__name__}")

    mesh_name = _topology_name(ds)
    mesh = _reconstruct_mesh(ds, mesh_name)
    element_dims = read_element_dimensions(ds)

    data_variables: dict[str, MeshVariable] = {}
    for name in ds.data_vars:
        da = ds[name]
        attrs = dict(da.attrs)
        if "location" not in attrs:
            continue
        da = _in_standard_layout(da, element_dims.get(str(attrs["location"])))
        nodata = attrs.get("_FillValue")
        data_variables[str(name)] = MeshVariable(
            name=str(name),
            location=str(attrs["location"]),
            mesh_name=str(attrs.get("mesh", mesh_name)),
            shape=tuple(da.shape),
            attributes=attrs,
            nodata=None if nodata is None else float(nodata),
            units=attrs.get("units"),
            standard_name=attrs.get("standard_name"),
            dimensions=tuple(str(d) for d in da.dims),
            _data=np.asarray(da.values),
        )

    # Re-attach each `<var>_active` companion to the variable it masks (issue #1331). The
    # companions carry no `location`, so the loop above skipped them as data variables.
    for name in ds.variables:
        da = ds[name]
        if da.attrs.get(ACTIVE_MASK_ATTR) != ACTIVE_MASK_ROLE:
            continue
        parent = da.attrs.get(ACTIVE_MASK_PARENT_ATTR)
        if parent in data_variables:
            var = data_variables[parent]
            da = _in_standard_layout(da, element_dims.get(var.location))
            var.active = np.asarray(da.values).astype(bool)

    return mesh, data_variables


def read_mesh_name(ds: Any) -> str:
    """The name of the topology variable a UGRID-CF dataset declares.

    ``from_xarray`` answers the mesh and its variables, which leaves the topology's own name
    unreachable to a caller that wants to keep it. Exposed separately so ``from_xarray``'s
    two-value contract stays as it is.

    Args:
        ds: The ``xarray.Dataset`` to read.

    Returns:
        The topology variable's name, or the default when the dataset names none.
    """
    return _topology_name(ds)


def read_crs_wkt(ds: Any) -> str | None:
    """The CRS WKT a UGRID-CF dataset declares, or `None`.

    `from_xarray` answers the mesh and its variables; the CRS lives beside them on a variable of its
    own, and the caller needs it to stamp the dataset it builds. Exposed separately so that the
    two-value contract of `from_xarray` stays as it is.

    A dataset opened from a file of another program is read as `MeshDataset.read_file` reads the
    file: first the variable that the `grid_mapping` of the node coordinates names, and then the
    ones of :func:`~pyramids.netcdf.ugrid.io.declared_crs_wkt`.

    Args:
        ds: The `xarray.Dataset` to read.

    Returns:
        str | None: The WKT string, or `None` when the dataset declares no CRS.
    """

    def attributes_of(name: str | None) -> Mapping[str, Any]:
        """The attributes of a variable, and none for a name the dataset does not have."""
        return ds.variables[name].attrs if name in ds.variables else {}

    named: str | None = _topology_name(ds)
    for attribute in ("node_coordinates", "grid_mapping"):
        variable = ds.variables.get(named)
        names = None if variable is None else _names_in(variable, attribute)
        named, _ = _split_pair(names)
    _, wkt = _crs_wkt_from_grid_mapping_attrs(attributes_of(named))
    return declared_crs_wkt(attributes_of) if wkt is None else wkt


def to_zarr(
    mesh: Mesh2d,
    data_variables: dict[str, MeshVariable],
    store: Any,
    mesh_name: str = DEFAULT_MESH_NAME,
    crs_wkt: str | None = None,
    **to_zarr_kwargs: Any,
) -> Any:
    """Write a mesh and its variables to a UGRID-encoded Zarr store.

    Routes through :func:`to_xarray` and ``xarray.Dataset.to_zarr``, so the connectivity
    ``start_index`` / ``_FillValue`` encoding is handled once in :func:`to_xarray` and never
    re-encoded here. ``xarray`` and ``zarr`` are optional and imported inside this function.

    Args:
        mesh: The mesh topology to write.
        data_variables: Mapping of variable name to :class:`MeshVariable`.
        store: A Zarr store -- a path, ``str``, or any ``MutableMapping`` ``to_zarr`` accepts.
        mesh_name: Name for the exported topology variable. Defaults to ``"mesh2d"``.
        crs_wkt: WKT of the CRS to encode, forwarded to :func:`to_xarray`. ``None`` writes no
            grid mapping. Defaults to ``None``.
        **to_zarr_kwargs: Extra keyword arguments forwarded to ``xarray.Dataset.to_zarr``
            (``mode`` defaults to ``"w"``).

    Returns:
        Whatever ``xarray.Dataset.to_zarr`` returns (a ``ZarrStore`` / delayed object).

    Raises:
        pyramids.errors.OptionalPackageDoesNotExist: ``xarray`` or ``zarr`` is not installed.
    """
    require_optional("zarr", _ZARR_HINT)
    ds = to_xarray(mesh, data_variables, mesh_name=mesh_name, crs_wkt=crs_wkt)
    to_zarr_kwargs.setdefault("mode", "w")
    return ds.to_zarr(store, **to_zarr_kwargs)


def from_zarr(
    store: Any, **open_zarr_kwargs: Any
) -> tuple[Mesh2d, dict[str, MeshVariable]]:
    """Read a mesh and its variables back from a UGRID-encoded Zarr store.

    The inverse of :func:`to_zarr`: opens the store with ``xarray.open_zarr`` and hands the dataset to
    :func:`from_xarray`. ``xarray`` and ``zarr`` are optional and imported inside this function.

    Args:
        store: A Zarr store -- a path, ``str``, or ``MutableMapping`` ``open_zarr`` accepts.
        **open_zarr_kwargs: Extra keyword arguments forwarded to ``xarray.open_zarr``.

    Returns:
        A ``(mesh, data_variables)`` tuple, as :func:`from_xarray` returns.

    Raises:
        pyramids.errors.OptionalPackageDoesNotExist: ``xarray`` or ``zarr`` is not installed.
    """
    return from_xarray(open_zarr_dataset(store, **open_zarr_kwargs))


def open_zarr_dataset(store: Any, **open_zarr_kwargs: Any) -> Any:
    """Open a Zarr store as an ``xarray.Dataset``, without decoding the mesh.

    :func:`from_zarr` answers the mesh and its variables, which leaves the CRS (a grid-mapping
    variable beside them) unreachable to a caller that needs to stamp it onto a dataset. Opening is
    therefore exposed on its own, so a caller can read both the mesh and
    :func:`read_crs_wkt` from one open.

    Args:
        store: A Zarr store -- a path, ``str``, or ``MutableMapping`` ``open_zarr`` accepts.
        **open_zarr_kwargs: Extra keyword arguments forwarded to ``xarray.open_zarr``.

    Returns:
        The opened ``xarray.Dataset``.

    Raises:
        pyramids.errors.OptionalPackageDoesNotExist: ``xarray`` or ``zarr`` is not installed.
    """
    require_optional("zarr", _ZARR_HINT)
    xr = import_xarray(_XARRAY_HINT.format(func="MeshDataset.from_zarr"))
    return xr.open_zarr(store, **open_zarr_kwargs)


def _chunks_in_file(chunks: Any, order: tuple[int, ...] | None) -> Any:
    """A chunk spec for the axes of a variable, as one for the axes of the file it is read from.

    Args:
        chunks: The spec: one size per axis, a size by axis number, or a value for every axis.
        order: The variable's own order of the file's axes, or `None` when they are the same.

    Returns:
        Any: The spec for the file. One value for every axis is returned as it is.
    """
    result = chunks
    if order is not None and isinstance(chunks, (tuple, list)):
        result = tuple(chunks[order.index(axis)] for axis in range(len(order)))
    elif order is not None and isinstance(chunks, dict):
        result = {
            order[axis] if isinstance(axis, int) else axis: size
            for axis, size in chunks.items()
        }
    return result


def chunked_variables(
    data_variables: dict[str, MeshVariable], chunks: Any = "auto"
) -> dict[str, Any]:
    """Return dask-backed arrays for the given mesh variables, for out-of-core reads.

    The lazy counterpart of reading `MeshVariable.data` eagerly: each variable becomes a
    `dask.array` so a large temporal variable can be reduced block by block without materialising
    the whole `(n_time, n_elements)` array. A file-backed variable (one carrying a source path) is
    wrapped with :func:`pyramids.netcdf._lazy.build_lazy_array` so its chunks are read straight from
    the store; an in-memory variable is wrapped with `dask.array.from_array`.

    A variable with neither -- a metadata-only variable, carrying a declared shape and dtype but no
    array and no source -- has nothing to chunk and is left out of the result, so the mapping can be
    smaller than the input.

    `dask` is optional and imported inside this function; a missing dask raises the backend
    install hint rather than failing with a bare import error.

    Args:
        data_variables: Mapping of variable name to :class:`MeshVariable`.
        chunks: Chunk spec forwarded to the lazy reader -- `"auto"` (default), an `int`, a
            `tuple`, or a `dict`. A size per axis counts the axes of the variable, also when the file
            stores them in another order.

    Returns:
        A `{name: dask.array}` mapping, one entry per variable that has readable data.

    Raises:
        pyramids.errors.OptionalPackageDoesNotExist: `dask` is not installed.
    """
    dask = import_dask(_DASK_HINT)
    da_mod = dask.array

    result: dict[str, Any] = {}
    for name, var in data_variables.items():
        if not var.has_data_source:
            continue
        source_path = var._source_path
        if source_path is not None:
            order = var._file_order
            lazy = require_compute_backend().read_array_lazy(
                None,
                path=source_path,
                variable_name=var.name,
                chunks=_chunks_in_file(chunks, order),
                orient=False,
            )
            result[name] = lazy if order is None else lazy.transpose(order)
        else:
            data = var.data
            if data is None:
                continue
            result[name] = da_mod.from_array(np.asarray(data), chunks=chunks)
    return result
