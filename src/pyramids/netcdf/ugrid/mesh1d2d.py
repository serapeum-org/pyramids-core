"""A coupled 1D2D container -- a :class:`Mesh1d`, a :class:`Mesh2d`, and the links between them.

A Delft3D FM / D-HYDRO coupled model carries two meshes at once: a 1D channel network
(:class:`~pyramids.netcdf.ugrid.mesh1d.Mesh1d`) and a 2D surface mesh
(:class:`~pyramids.netcdf.ugrid.mesh.Mesh2d`), stitched together by **1D-2D contacts** -- the
``link1d2d`` of a D-Flow FM file, the UGRID ``contacts`` variable. Each contact couples one 1D
mesh node to one 2D mesh face, so water routed through a channel enters the surface cell it
overlies and vice versa.

:class:`Mesh1d2d` represents that coupled model with the links intact: the two meshes as
first-class objects, and the contacts as a pair of index arrays (one into the 1D nodes, one into
the 2D faces). It derives each contact's geometry -- the segment from the 1D node to the 2D face
centroid -- and exports the contacts as a GeoDataFrame.

Like :class:`Mesh1d` and :class:`~pyramids.netcdf.ugrid.branches.Network`, this type holds pure
geometry and numpy arrays with no file I/O: reading or writing the ``link1d2d`` / ``contacts``
NetCDF group is a driver's job, not this class's.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from osgeo import gdal
from pyproj import CRS as PyProjCRS
from shapely.geometry import LineString

from pyramids.netcdf.cf import write_global_attributes
from pyramids.netcdf.ugrid._drivers import _read_object_through_driver
from pyramids.netcdf.ugrid.io import write_ugrid_1d2d
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.models import (
    DEFAULT_MESH1D_NAME,
    DEFAULT_MESH_NAME,
    UGRID_CONVENTIONS,
)

__all__ = ["Mesh1d2d"]


def _resolve_contact_crs(crs: Any) -> PyProjCRS | None:
    """Normalise a CRS declaration to a ``pyproj.CRS`` (or ``None``).

    Accepts the same forms as :class:`~pyramids.netcdf.ugrid.branches.Network` does: an EPSG
    code, a WKT string, a PROJ string, or an existing ``pyproj.CRS``. ``None`` means "no CRS
    declared".

    Args:
        crs: The CRS declaration, or ``None``.

    Returns:
        pyproj.CRS | None: The resolved CRS, or ``None`` when none was given.
    """
    if crs is None:
        resolved: PyProjCRS | None = None
    elif isinstance(crs, PyProjCRS):
        resolved = crs
    else:
        resolved = PyProjCRS.from_user_input(crs)
    return resolved


def _warn_on_crs_override(
    resolved: PyProjCRS | None,
    crs_1d: PyProjCRS | None,
    crs_2d: PyProjCRS | None,
) -> None:
    """Warn when an explicit CRS silently overrides a mesh's own declared CRS.

    Args:
        resolved: The explicit CRS that won, or ``None``.
        crs_1d: The 1D mesh's declared CRS, or ``None``.
        crs_2d: The 2D mesh's declared CRS, or ``None``.
    """
    if resolved is None:
        return
    for label, mesh_crs in (("mesh1d", crs_1d), ("mesh2d", crs_2d)):
        if mesh_crs is not None and mesh_crs != resolved:
            warnings.warn(
                f"explicit crs {resolved.to_string()} overrides {label}'s declared "
                f"CRS {mesh_crs.to_string()}",
                stacklevel=4,
            )


class Mesh1d2d:
    """A coupled 1D2D model: a :class:`Mesh1d`, a :class:`Mesh2d`, and their 1D-2D contacts.

    Holds the two meshes as first-class objects and the contacts as two aligned index arrays --
    :attr:`contact_1d_node` into the 1D mesh's nodes and :attr:`contact_2d_face` into the 2D
    mesh's faces, both 0-based positional -- plus optional per-contact identifiers and an
    optional CRS. It owns no file I/O and no GDAL objects: reading or writing a ``link1d2d`` /
    UGRID ``contacts`` group is a driver's concern, mirroring :class:`Mesh1d` and
    :class:`~pyramids.netcdf.ugrid.branches.Network`.

    A single coupled model lives in one coordinate system, so if both meshes declare a CRS they
    must agree; the container's own :attr:`crs` is the explicit one when given, else the 1D
    mesh's, else the 2D mesh's.

    Attributes:
        _mesh1d: The 1D channel network.
        _mesh2d: The 2D surface mesh.
        _contact_1d_node: Per-contact 1D node index (n_contact,), 0-based positional.
        _contact_2d_face: Per-contact 2D face index (n_contact,), 0-based positional.
        _contact_ids: Optional per-contact identifiers (n_contact,), or ``None``.
        _crs: Optional ``pyproj.CRS`` shared by both meshes and the contacts.

    Examples:
        - Couple a 3-node chain to a 2-face mesh with two contacts and read a link back:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
            >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
            >>> from pyramids.netcdf.ugrid.mesh1d import Mesh1d
            >>> from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
            >>> chain = Mesh1d.from_arrays(
            ...     np.array([0.0, 1.0, 2.0]),
            ...     np.array([0.0, 0.0, 0.0]),
            ...     np.array([[0, 1], [1, 2]]),
            ... )
            >>> surface = Mesh2d(
            ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=Connectivity(
            ...         data=np.array([[0, 1, 2], [1, 3, 2]]),
            ...         fill_value=-1,
            ...         cf_role="face_node_connectivity",
            ...         original_start_index=0,
            ...     ),
            ... )
            >>> coupled = Mesh1d2d(
            ...     mesh1d=chain,
            ...     mesh2d=surface,
            ...     contact_1d_node=np.array([0, 2]),
            ...     contact_2d_face=np.array([0, 1]),
            ... )
            >>> coupled.n_contact
            2
            >>> list(coupled.contact_geometry(0).coords)[0]
            (0.0, 0.0)

            ```
    """

    def __init__(
        self,
        mesh1d: Mesh1d,
        mesh2d: Mesh2d,
        contact_1d_node: np.ndarray,
        contact_2d_face: np.ndarray,
        contact_ids: np.ndarray | None = None,
        crs: Any = None,
    ):
        """Initialise a coupled 1D2D container from two meshes and their contacts.

        Args:
            mesh1d: The 1D channel network.
            mesh2d: The 2D surface mesh.
            contact_1d_node: Per-contact 1D node index, shape ``(n_contact,)``, 0-based
                positional into ``mesh1d``'s nodes.
            contact_2d_face: Per-contact 2D face index, shape ``(n_contact,)``, 0-based
                positional into ``mesh2d``'s faces. Aligned with ``contact_1d_node``.
            contact_ids: Optional per-contact identifiers, shape ``(n_contact,)`` (``str`` or
                ``int``). Defaults to None (the positional index is used in exports).
            crs: Optional CRS declaration -- an EPSG code, WKT string, PROJ string, or
                ``pyproj.CRS`` -- resolved like
                :class:`~pyramids.netcdf.ugrid.branches.Network`'s. When None, the 1D mesh's
                CRS is taken, falling back to the 2D mesh's. Defaults to None.

        Raises:
            TypeError: ``mesh1d`` is not a :class:`Mesh1d`, or ``mesh2d`` is not a
                :class:`Mesh2d` (e.g. the two were passed in the wrong order).
            ValueError: ``contact_1d_node``, ``contact_2d_face`` or (when given)
                ``contact_ids`` differ in length; any ``contact_1d_node`` is outside
                ``[0, mesh1d.n_node)``; any ``contact_2d_face`` is outside
                ``[0, mesh2d.n_face)``; or the two meshes declare different CRSs (a coupled
                model lives in a single coordinate system).
        """
        if not isinstance(mesh1d, Mesh1d):
            raise TypeError(
                f"mesh1d must be a Mesh1d, got {type(mesh1d).__name__}; the 1D network and "
                f"2D surface mesh may have been passed in the wrong order."
            )
        if not isinstance(mesh2d, Mesh2d):
            raise TypeError(
                f"mesh2d must be a Mesh2d, got {type(mesh2d).__name__}; the 1D network and "
                f"2D surface mesh may have been passed in the wrong order."
            )
        self._mesh1d = mesh1d
        self._mesh2d = mesh2d
        self._contact_1d_node = np.asarray(contact_1d_node, dtype=np.intp)
        self._contact_2d_face = np.asarray(contact_2d_face, dtype=np.intp)
        self._contact_ids = None if contact_ids is None else np.asarray(contact_ids)
        self._validate()
        self._crs = self._reconcile_crs(crs)

    def _validate(self) -> None:
        """Check the contact arrays agree in length and index real mesh elements.

        Raises:
            ValueError: ``contact_1d_node`` and ``contact_2d_face`` differ in length;
                ``contact_ids`` is given with a different length; any ``contact_1d_node`` is
                outside ``[0, mesh1d.n_node)``; or any ``contact_2d_face`` is outside
                ``[0, mesh2d.n_face)``.
        """
        n_contact = self._contact_1d_node.shape[0]
        if self._contact_2d_face.shape[0] != n_contact:
            raise ValueError(
                f"contact_1d_node and contact_2d_face must have the same length; got "
                f"{n_contact} and {self._contact_2d_face.shape[0]}"
            )
        if self._contact_ids is not None and self._contact_ids.shape[0] != n_contact:
            raise ValueError(
                f"contact_ids must have one entry per contact ({n_contact}); got "
                f"{self._contact_ids.shape[0]}"
            )
        n_node = self._mesh1d.n_node
        if n_contact and (
            int(self._contact_1d_node.min()) < 0
            or int(self._contact_1d_node.max()) >= n_node
        ):
            raise ValueError(
                f"every contact_1d_node must index a 1D node in [0, {n_node - 1}]; got values "
                f"outside that range for a mesh1d of {n_node} node(s)"
            )
        n_face = self._mesh2d.n_face
        if n_contact and (
            int(self._contact_2d_face.min()) < 0
            or int(self._contact_2d_face.max()) >= n_face
        ):
            raise ValueError(
                f"every contact_2d_face must index a 2D face in [0, {n_face - 1}]; got values "
                f"outside that range for a mesh2d of {n_face} face(s)"
            )

    def _reconcile_crs(self, crs: Any) -> PyProjCRS | None:
        """Resolve the one CRS a coupled model lives in.

        An explicit ``crs`` wins. Otherwise the 1D mesh's CRS is taken, falling back to the 2D
        mesh's. Either way, if both meshes declare a CRS they must agree -- a single coupled
        model cannot span two coordinate systems.

        Args:
            crs: The explicit CRS declaration, or ``None`` to inherit from the meshes.

        Returns:
            pyproj.CRS | None: The resolved CRS, or ``None`` when none was declared anywhere.

        Raises:
            ValueError: The two meshes declare different CRSs.
        """
        crs_1d = _resolve_contact_crs(self._mesh1d.crs)
        crs_2d = _resolve_contact_crs(self._mesh2d.crs)
        if crs is not None:
            # An explicit crs wins -- including resolving a disagreement between the two
            # meshes -- but a silent override of a declared mesh CRS is a coordinate-system
            # mismatch worth a warning (raised by the helper).
            resolved = _resolve_contact_crs(crs)
            _warn_on_crs_override(resolved, crs_1d, crs_2d)
        elif crs_1d is not None and crs_2d is not None and crs_1d != crs_2d:
            raise ValueError(
                f"mesh1d and mesh2d declare different CRSs ({crs_1d.to_string()} and "
                f"{crs_2d.to_string()}); a coupled 1D2D model lives in one CRS."
            )
        else:
            resolved = crs_1d if crs_1d is not None else crs_2d
        return resolved

    @classmethod
    def read_file(
        cls,
        path: str | Path,
        mesh_name: str | None = None,
        driver: str | None = None,
        lazy: bool = True,
        **options: Any,
    ) -> Mesh1d2d:
        """Read a coupled 1D2D model from a file, through a registered mesh driver (#1701).

        The 1D2D counterpart of :meth:`MeshDataset.read_file` and :meth:`Mesh1d.read_file`. A
        coupled model -- a 1D network, a 2D surface mesh, and the `link1d2d` / UGRID
        `contacts` that couple them -- is a plugin's concern: pyramids' built-in UGRID
        reader builds one mesh at a time and does not read the contacts, so a
        :class:`Mesh1d2d` always comes from a driver (for example a D-Flow FM `_net.nc`).
        :meth:`MeshDataset.read_all` reads the two meshes without them.

        Args:
            path: Path to the file.
            mesh_name: Which topology to read, for a file declaring more than one. `None`
                (the default) takes the driver's default.
            driver: Name of a registered mesh driver to use, bypassing detection. `None`
                (the default) detects from the suffix. A reserved name (the built-in reader)
                is refused -- it cannot build a coupled model.
            lazy: Forwarded to the driver verbatim.
            **options: Format-specific read settings, passed to the driver uninterpreted --
                the read counterpart of the write path's `**options` (issue #1749).

        Returns:
            Mesh1d2d: The coupled model the driver read.

        Raises:
            FileNotFoundError: The file does not exist.
            IsADirectoryError: `path` is a directory no installed driver claims.
            UnsupportedMeshFormatError: No installed driver reads the file; the named driver
                is the built-in reader; or the driver returned a different mesh type.

        Examples:
            - Read a D-Flow FM 1D2D model, letting detection find the driver:
                ```python
                >>> from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
                >>> model = Mesh1d2d.read_file("FlowFM_net.nc")      # doctest: +SKIP
                >>> model.n_contact                                   # doctest: +SKIP
                42

                ```
        """
        return _read_object_through_driver(
            path,
            driver,
            mesh_name,
            lazy,
            cls=cls,
            type_label="a coupled 1D2D model (two meshes and their link1d2d contacts)",
            **options,
        )

    def to_file(
        self,
        path: str | Path,
        mesh1d_name: str = DEFAULT_MESH1D_NAME,
        mesh2d_name: str = DEFAULT_MESH_NAME,
    ) -> None:
        """Write this coupled 1D2D model to UGRID NetCDF (issue #1738).

        Serialises both meshes and their contacts into one file: the ``mesh1d``
        discretisation, the ``mesh2d`` surface, and a ``link1d2d`` ``mesh_topology_contact``
        variable carrying the ``(n_contact, 2)`` 1D-node / 2D-face index table (0-based). The
        counterpart of :meth:`read_file`; the serialisation lives in
        :func:`~pyramids.netcdf.ugrid.io.write_ugrid_1d2d`, so a driver re-serialising a coupled
        model does not hand-roll the UGRID layout.

        Args:
            path: Output file path.
            mesh1d_name: Name for the 1D topology variable. Defaults to ``"mesh1d"``.
            mesh2d_name: Name for the 2D topology variable. Defaults to ``"mesh2d"``.

        Examples:
            - Write a coupled model and confirm the file exists:
                ```python
                >>> import numpy as np, tempfile, os
                >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
                >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
                >>> from pyramids.netcdf.ugrid.mesh1d import Mesh1d
                >>> from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
                >>> chain = Mesh1d.from_arrays(
                ...     np.array([0.0, 1.0, 2.0]),
                ...     np.array([0.0, 0.0, 0.0]),
                ...     np.array([[0, 1], [1, 2]]),
                ... )
                >>> surface = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=Connectivity(
                ...         data=np.array([[0, 1, 2], [1, 3, 2]]),
                ...         fill_value=-1,
                ...         cf_role="face_node_connectivity",
                ...         original_start_index=0,
                ...     ),
                ... )
                >>> model = Mesh1d2d(
                ...     mesh1d=chain, mesh2d=surface,
                ...     contact_1d_node=np.array([0, 2]), contact_2d_face=np.array([0, 1]),
                ... )
                >>> out = os.path.join(tempfile.mkdtemp(), "coupled.nc")
                >>> model.to_file(out)
                >>> os.path.exists(out)
                True

                ```
        """
        crs_wkt = self._crs.to_wkt() if self._crs is not None else None
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(path))
        rg = ds.GetRootGroup()
        write_ugrid_1d2d(rg, self, mesh1d_name, mesh2d_name, crs_wkt)
        write_global_attributes(rg, {"Conventions": UGRID_CONVENTIONS})
        ds = None

    @property
    def mesh1d(self) -> Mesh1d:
        """The 1D channel network."""
        return self._mesh1d

    @property
    def mesh2d(self) -> Mesh2d:
        """The 2D surface mesh."""
        return self._mesh2d

    @property
    def n_contact(self) -> int:
        """Number of 1D-2D contacts (links)."""
        return int(self._contact_1d_node.shape[0])

    @property
    def contact_1d_node(self) -> np.typing.NDArray:
        """Per-contact 1D node index (n_contact,), 0-based positional."""
        return self._contact_1d_node

    @property
    def contact_2d_face(self) -> np.typing.NDArray:
        """Per-contact 2D face index (n_contact,), 0-based positional."""
        return self._contact_2d_face

    @property
    def contact_ids(self) -> np.typing.NDArray | None:
        """Per-contact identifiers (n_contact,), or ``None`` when none were given."""
        return self._contact_ids

    @property
    def crs(self) -> PyProjCRS | None:
        """The coordinate reference system shared by both meshes and the contacts, or ``None``."""
        return self._crs

    def contact_geometry(self, index: int) -> LineString:
        """Return the geometry of one contact.

        A contact is the straight segment from its 1D node ``(mesh1d.node_x[j],
        mesh1d.node_y[j])`` to its 2D face centroid ``mesh2d.face_centroids[k]``.

        Args:
            index: The contact's position, in contact order.

        Returns:
            shapely.geometry.LineString: The 1D-node-to-2D-face-centroid segment.

        Raises:
            IndexError: ``index`` is not in ``[0, n_contact)``.
        """
        if not 0 <= index < self.n_contact:
            raise IndexError(
                f"contact index {index} out of range for {self.n_contact} contact(s)"
            )
        node = int(self._contact_1d_node[index])
        face = int(self._contact_2d_face[index])
        face_x, face_y = self._mesh2d.face_centroids
        start = (float(self._mesh1d.node_x[node]), float(self._mesh1d.node_y[node]))
        end = (float(face_x[face]), float(face_y[face]))
        return LineString([start, end])

    def contact_geometries(self) -> list[LineString]:
        """Return one geometry per contact, in contact order.

        Returns:
            list: A :class:`shapely.geometry.LineString` per contact, each the segment from a
            1D node to a 2D face centroid.
        """
        return [self.contact_geometry(index) for index in range(self.n_contact)]

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """Convert the contacts to a GeoDataFrame, one row per contact.

        The frame has a ``contact_id`` column (the identifier, or the positional index when
        :attr:`contact_ids` is None), ``node_1d`` and ``face_2d`` columns (the coupled 1D node
        and 2D face indices), and a ``geometry`` column (the contact :meth:`contact_geometry`).
        The CRS is stamped from :attr:`crs` when the container has one, mirroring
        :meth:`~pyramids.netcdf.ugrid.branches.Network.to_geodataframe`.

        Returns:
            geopandas.GeoDataFrame: One row per contact, in contact order.
        """
        if self._contact_ids is not None:
            contact_id = list(self._contact_ids)
        else:
            contact_id = list(range(self.n_contact))
        gdf = gpd.GeoDataFrame(
            {
                "contact_id": contact_id,
                "node_1d": list(self._contact_1d_node),
                "face_2d": list(self._contact_2d_face),
                "geometry": self.contact_geometries(),
            }
        )
        if self._crs is not None:
            gdf = gdf.set_crs(self._crs)
        return gdf

    def mesh1d_geodataframe(self) -> gpd.GeoDataFrame:
        """Return the 1D mesh as a GeoDataFrame.

        Convenience delegator to :meth:`Mesh1d.to_geodataframe` (one LineString per edge).

        Returns:
            geopandas.GeoDataFrame: The 1D mesh's edges.
        """
        return self._mesh1d.to_geodataframe()
