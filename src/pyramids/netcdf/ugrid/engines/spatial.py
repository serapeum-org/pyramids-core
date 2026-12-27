"""Spatial engine for :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` (``mesh.spatial``).

Owns the spatial-subset / reprojection / resampling family -- ``crop`` (polygon or bbox),
``subset_by_bounds`` (axis-aligned envelope), ``to_crs`` (reproject node coordinates),
`set_crs` (declare a CRS without warping) and `regrid` (move a variable onto another
mesh). Mirrors the raster `Dataset.spatial` engine; the per-operation maths live in
:mod:`pyramids.netcdf.ugrid.spatial` (the subsetters) and :mod:`pyramids.netcdf.ugrid.mesh`,
with the CRS helpers in :mod:`pyramids.base.crs`, so none of them imports ``ugrid.dataset`` and
the import graph stays acyclic.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from pyproj import Transformer

from pyramids.base._bbox import Bbox
from pyramids.base._cf_history import stamps_history
from pyramids.base._errors import CRSError
from pyramids.base.crs import (
    crs_from_user_input,
    crs_spec,
    epsg_from_user_input,
    sr_from_epsg,
    sr_from_wkt,
)
from pyramids.netcdf.ugrid import regrid as _regrid
from pyramids.netcdf.ugrid._facades import _MeshFacades
from pyramids.netcdf.ugrid.engines._base import _MeshEngine
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.spatial import (
    checked_box,
    clip_mesh,
    crop_to_box,
    resolve_crs,
    wrap_mesh_longitude,
)
from pyramids.netcdf.ugrid.vector_ops import in_mesh_crs

if TYPE_CHECKING:
    from pyramids.netcdf.ugrid.dataset import MeshDataset


class _MeshSpatial(_MeshEngine):
    """Spatial ops for a mesh: crop, to_crs, set_crs, regrid (`mesh.spatial`)."""

    __slots__ = ()

    def set_crs(self, crs: str | None = None, epsg: int | None = None) -> None:
        """Assign a CRS to a mesh that has none — no reprojection.

        Exactly one of *crs* or *epsg* must be given. The CRS is written
        in place to the dataset **and** the underlying :class:`Mesh2d`,
        so :attr:`epsg`, :attr:`crs_wkt`, and :attr:`crs` all reflect
        the new value immediately.

        This is the complement of :meth:`to_crs`, which *reprojects*
        coordinates. ``set_crs`` only declares the coordinate system the
        existing coordinates are already in.

        Args:
            crs: WKT string describing the CRS.
            epsg: EPSG code (e.g. ``4326``).

        Raises:
            ValueError: If neither *crs* nor *epsg* is provided, or if
                both are provided.
        """
        wkt, crs_obj = resolve_crs(self._ds._mesh, crs=crs, epsg=epsg)
        self._ds._crs_wkt = wkt
        self._ds._cached_crs = crs_obj
        # Keep the fourth slot from going stale (D4): topo_info.crs_wkt is only read back
        # on the read path, but leaving it behind after set_crs is a loaded gun.
        if self._ds._topology_info is not None:
            self._ds._topology_info = replace(self._ds._topology_info, crs_wkt=wkt)

    @stamps_history()
    def crop(
        self,
        mask: Any = None,
        touch: bool = True,
        *,
        bbox: Bbox | list[float] | None = None,
        epsg: int | None = None,
    ) -> MeshDataset:
        """Crop the mesh to a polygon mask or a bbox — the unstructured-mesh analogue of crop.

        The mesh equivalent of :meth:`pyramids.dataset.engines.spatial._Spatial.crop` / :meth:`NetCDFBase.crop`. Rather
        than warping a raster, it selects the **faces** that fall inside the region (renumbering the
        node connectivity for the resulting sub-mesh) and keeps the data on the surviving elements.
        This is THE mesh spatial-subset method, named ``crop`` to match the raster
        ``Dataset.crop`` / ``NetCDFBase.crop``. It selects faces through the shared ``clip_mesh``
        (polygon) and ``subset_by_bounds`` (bbox) helpers directly; :meth:`clip` (on the
        analysis engine) and :meth:`subset_by_bounds` are deprecated aliases of it (#1688).

        Args:
            mask (Any):
                Polygon mask — a shapely geometry, ``GeoDataFrame``, or ``FeatureCollection``.
                Features that declare a CRS are reprojected to the mesh's.
                Mutually exclusive with ``bbox``.
            touch (bool):
                Applies only to a polygon ``mask``: if ``True`` (default), keep faces that touch the
                mask boundary; if ``False``, keep only faces fully inside it. Ignored for ``bbox``,
                which always selects faces by its axis-aligned envelope (``subset_by_bounds``).
                Defaults to True.
            bbox (tuple or list of 4 floats, keyword-only):
                ``(west, south, east, north)`` in the mesh CRS, or in ``epsg`` when supplied. Accepts
                a tuple or a list. Selects the faces whose centre is in the box; not affected by
                ``touch``. In degrees, `west > east` is a box across the 180 line. A side may be
                infinite when the box is in the mesh CRS. In another CRS only the south or north
                of a box in degrees may be, and ends at the pole. Mutually exclusive with
                ``mask``.
            epsg (int, keyword-only):
                CRS of ``bbox``. When it differs from the mesh CRS the box is reprojected to the mesh
                CRS and subset by its envelope; when it equals the mesh CRS it is a no-op. Defaults to
                the mesh CRS.

        Returns:
            MeshDataset: A new sub-mesh — faces inside the region, connectivity renumbered, and data
                variables subset to the surviving elements.

        Raises:
            ValueError: If both ``mask`` and ``bbox`` are supplied; if ``bbox`` is not a 4-tuple,
                holds a `NaN` or has no width or height; if it crosses the 180 line, which the
                mesh does not reach; or if ``epsg`` is given for a ``bbox`` but the mesh has no CRS
                to reproject into.
            TypeError: If neither ``mask`` nor ``bbox`` is supplied.

        Examples:
            - Crop a mesh to a polygon (faces intersecting it survive):
                ```python
                >>> from shapely.geometry import Polygon
                >>> from pyramids.netcdf import MeshDataset
                >>> ug = MeshDataset.read_file("mesh.nc")                        # doctest: +SKIP
                >>> sub = ug.spatial.crop(Polygon([(-1, -1), (0, -1), (0, 1), (-1, 1)]))  # doctest: +SKIP
                >>> sub.n_face <= ug.n_face                                       # doctest: +SKIP
                True

                ```
            - Crop to a bounding box in the mesh's own CRS:
                ```python
                >>> sub = ug.spatial.crop(bbox=(-1.0, -1.0, 0.0, 1.0))            # doctest: +SKIP

                ```

        See Also:
            clip: Deprecated polygon-mask alias of ``crop(mask)`` on the analysis engine.
            subset_by_bounds: Deprecated bbox alias of ``crop(bbox=...)``.
            pyramids.dataset.Dataset.crop: The raster equivalent on a gridded dataset.
        """
        # Geometric subsetting of a 1D mesh (selecting nodes/edges inside a region) is a planned
        # follow-up to #1652, not part of it. Until it lands, refuse a 1D mesh cleanly rather
        # than crash in the face-based subsetter.
        self._ds._require_mesh2d("cropping to a region (crop)")
        if bbox is not None:
            if mask is not None:
                raise ValueError("crop accepts either `mask` or `bbox`, not both")
            result = self._crop_to_bbox(bbox, epsg)
        elif mask is not None:
            # Call the private clipper directly. This used to avoid a deprecation warning
            # from the `analysis.clip` alias; that alias was removed at 0.90.0 and
            # `analysis.clip` is the value clamp now, so this is the only route left.
            features = in_mesh_crs(mask, self._ds.crs)
            mesh, data_variables = clip_mesh(self._ds, features, touch=touch)
            result = self._ds._wrap_subset(mesh, data_variables)
        else:
            raise TypeError(
                "crop requires a `mask` (polygon) or a `bbox` (west, south, east, north) tuple"
            )
        return result

    def _crop_to_bbox(self, bbox: Any, epsg: Any, densify: int = 21) -> MeshDataset:
        """The faces whose centres are in a box, for `crop` and `selection.subset`.

        Args:
            bbox: `(west, south, east, north)` in `epsg`.
            epsg: The CRS of `bbox`, or `None` for the mesh's own.
            densify: Points per box edge used when reprojecting.

        Returns:
            MeshDataset: The sub-mesh.

        Raises:
            ValueError: `bbox` cannot be a box, or cannot be placed on the mesh.
        """
        self._ds._require_mesh2d("cropping to a region (crop)")
        native = self._ds.crs
        source = None if epsg is None else crs_from_user_input(epsg)
        frame = native if source is None else source
        edges = checked_box(bbox, wraps=frame is not None and frame.is_geographic)
        if source is not None and native is None:
            raise ValueError(
                f"cannot reproject a bbox given in {epsg!r} into a mesh that has no CRS; leave "
                "its CRS out (no `epsg`, or `crs=None`) to treat the bbox as native coordinates"
            )
        if source is not None and source.to_epsg() == self._ds.epsg is not None:
            source = None
        return self._ds._wrap_subset(*crop_to_box(self._ds, edges, source, densify))

    @stamps_history()
    def to_crs(
        self,
        crs: int | str | Any = None,
        *,
        to_epsg: int | str | Any = None,
    ) -> MeshDataset:
        """Reproject all node coordinates to a new CRS.

        Uses pyproj.Transformer to reproject node coordinates.
        Face/edge center coordinates are recomputed after reprojection.
        Data values are preserved — only the *horizontal* coordinates change.

        The **vertical** coordinate is not one of them: a reprojection moves nodes, not layers,
        so the result carries this mesh's
        :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate` -- its sigma levels
        or z-levels, with their ``units`` and ``positive`` sense -- unchanged (issue #1743), and
        its :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.volume_topology` with it, since
        renumbering nothing leaves the face-to-volume map valid.

        A carried :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.network` is the one piece
        that is neither left behind nor carried untouched: its vertex geometry *is* horizontal
        coordinates, so it is reprojected with the nodes and the result records the new CRS on
        the network as well as on the dataset (issue #1752). Its ``branch_ids``,
        ``vertices_per_branch`` and ``edge_length`` are topology and a declared length rather
        than coordinates, so those three travel unchanged. The source dataset's network is left
        as it was -- a new one is built.

        Args:
            crs: The target CRS, in any form `pyproj.CRS.from_user_input` accepts — an
                EPSG reference number (`3857`), an authority string (`"EPSG:3857"`,
                `"ESRI:54030"` for Robinson), a bare numeric string (`"3857"`), a PROJ4 or
                WKT string, or a `pyproj.CRS`. This matches `Dataset.to_crs` and
                `Spatial.to_crs`; a mesh is no longer the one layer that takes a bare code
                only. A CRS without an EPSG code — most globe and custom projections — is now
                a valid target.
            to_epsg: Deprecated alias of `crs` (removed in 0.90.0); passing both raises. This
                was the mesh's ONLY parameter before #1816, so it was the one spelling that
                `NetCDFBase.to_crs` is deleting — see that method, which handles the pair the
                same way.

        Returns:
            New MeshDataset with reprojected coordinates.

        Raises:
            ValueError: The mesh declares neither an EPSG code nor a WKT, so there is no
                source CRS to reproject from.
            pyramids.base._errors.CRSError: The target CRS cannot be interpreted.

        Examples:
            - Reproject to an authority string, which used to be rejected (#1404):
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... )
                >>> mesh.spatial.set_crs(epsg=4326)
                >>> mesh.spatial.to_crs("EPSG:3857").epsg
                3857
                >>> mesh.spatial.to_crs(3857).epsg
                3857

                ```
            - Reproject to a CRS that has no EPSG code (Robinson); the result keeps its WKT
                and reports `epsg` as `None`:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... )
                >>> mesh.spatial.set_crs(epsg=4326)
                >>> robinson = mesh.spatial.to_crs("ESRI:54030")
                >>> robinson.epsg is None
                True
                >>> "Robinson" in robinson.crs.name
                True

                ```
            - The nodes move, the sigma levels do not (#1743):
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import (
                ...     LayerCoordinate, Mesh2d, MeshDataset, MeshVariable
                ... )
                >>> mesh = Mesh2d(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ... )
                >>> salinity = MeshVariable(
                ...     name="salinity", location="face", mesh_name="mesh2d", shape=(4, 2),
                ...     dimensions=("nmesh2d_layer", "mesh2d_nFaces"),
                ... ).with_data(np.arange(8.0).reshape(4, 2))
                >>> md = MeshDataset(
                ...     mesh, {"salinity": salinity}, {},
                ...     layer_coordinate=LayerCoordinate(
                ...         values=[-0.875, -0.625, -0.375, -0.125],
                ...         standard_name="ocean_sigma_coordinate", units="1", positive="up",
                ...     ),
                ... )
                >>> md.spatial.set_crs(epsg=4326)
                >>> moved = md.spatial.to_crs("EPSG:3857")
                >>> round(float(moved.mesh.node_x[1]), 2)
                111319.49
                >>> moved.layer_coordinate.values.tolist()
                [-0.875, -0.625, -0.375, -0.125]
                >>> moved.layer_coordinate.units, moved.layer_coordinate.positive
                ('1', 'up')

                ```
        """
        if to_epsg is not None:
            if crs is not None:
                raise ValueError("to_crs: pass either `crs` or `to_epsg`, not both")
            warnings.warn(
                "`to_epsg=` is deprecated and will be removed in 0.90.0; use `crs=` "
                "(it takes any CRS form, not just an EPSG code).",
                DeprecationWarning,
                # The caller, past the frame `stamps_history` adds.
                stacklevel=3,
            )
            crs = to_epsg
        if crs is None:
            raise TypeError("to_crs() missing the required CRS argument `crs`")
        # The mesh may describe its CRS by WKT alone, with no EPSG code to
        # resolve; `crs_spec` returns whichever of the two is usable, so a
        # projected mesh stops being refused for a CRS it plainly has.
        source_crs = crs_spec(self._ds.epsg, self._ds.crs_wkt)
        if source_crs is None:
            raise ValueError(
                "Cannot reproject: source CRS is unknown. "
                "Set CRS before calling to_crs()."
            )

        # Both sides go through `crs_from_user_input` as-is, so a mesh in a CRS whose
        # code only GDAL's PROJ database carries still reprojects (issue #943), and the
        # target accepts the same range of inputs the source does. Prefixing `EPSG:` onto
        # the target was the bug (#1404): it built the nonsense `EPSG:EPSG:3857` /
        # `EPSG:+proj=robin` / `EPSG:PROJCS[...]` for anything other than a bare integer,
        # the exact hazard the source comment above warns about.
        target_crs = crs_from_user_input(crs)
        transformer = Transformer.from_crs(
            crs_from_user_input(source_crs),
            target_crs,
            always_xy=True,
        )
        mesh = self._ds._mesh
        new_node_x, new_node_y = transformer.transform(mesh.node_x, mesh.node_y)

        new_mesh = self._reproject_mesh(mesh, transformer, new_node_x, new_node_y)

        # The stored WKT comes from the resolved target. When the target carries an EPSG
        # code, `sr_from_epsg` gives GDAL's authority WKT -- byte-for-byte what this method
        # produced before #1404 for every coded target (keeping the child datum / spheroid /
        # primem AUTHORITY nodes a WKT2->WKT1 round-trip drops, and, for a code only GDAL's
        # PROJ database carries (#943), the sole place that code survives at all). The code
        # is recovered with `epsg_from_user_input`, not `target_crs.to_epsg()`: pyproj's own
        # `to_epsg()` returns None for those GDAL-only codes, and `epsg_from_user_input`
        # verifies the candidate against the parsed definition (`IsSame`), so a near-match or
        # a relabelled authority is refused rather than silently stored. A genuinely
        # code-less CRS (Robinson, a PROJ4 string) raises `CRSError` there; its WKT comes
        # from the already-resolved `target_crs`, not a second resolution of the input.
        try:
            target_epsg = epsg_from_user_input(crs)
        except CRSError:
            srs = sr_from_wkt(target_crs.to_wkt())
        else:
            srs = sr_from_epsg(target_epsg)
        new_crs_wkt = srs.ExportToWkt()

        new_topo_info = None
        if self._ds._topology_info is not None:
            new_topo_info = replace(self._ds._topology_info, crs_wkt=new_crs_wkt)

        # `type(self._ds)` and `file_name`, as every other derivation does: hard-coding
        # `MeshDataset(` silently downgraded a subclass, and dropping `file_name` made the
        # attribute unreliable rather than absent.
        result = type(self._ds)(
            mesh=new_mesh,
            data_variables=self._ds._data_variables,
            global_attributes=self._ds._global_attributes,
            topology_info=new_topo_info,
            crs_wkt=new_crs_wkt,
            file_name=self._ds._file_name,
            volume_topology=self._ds._volume_topology,
            # Reprojection moves nodes, not layers, so the vertical coordinate still describes
            # the result (issue #1743). `volume_topology` is carried for the same reason: a
            # reprojection renumbers nothing, so its face->volume map stays valid.
            layer_coordinate=self._ds._layer_coordinate,
            network=self._reproject_network(
                self._ds._network, transformer, new_crs_wkt
            ),
        )
        return result

    @staticmethod
    def _reproject_network(
        network: Any,
        transformer: Transformer,
        new_crs_wkt: str | None,
    ) -> Any:
        """Reproject a carried branch network's vertex geometry, or pass ``None`` through.

        Carrying the network untouched would be worse than dropping it: ``Network._crs``
        describes its vertex coordinates, so an unreprojected branch layer would sit in the old
        CRS inside a dataset that claims the new one. ``branch_ids`` and ``vertices_per_branch``
        are topology and ``edge_length`` is a *declared* per-branch length rather than a
        coordinate, so all three travel unchanged (issue #1752).

        Args:
            network: The carried :class:`Network`, or ``None`` when the dataset carries none.
            transformer: The same ``pyproj`` transformer used for the mesh nodes.
            new_crs_wkt: WKT of the target CRS, recorded on the rebuilt network.

        Returns:
            Network | None: The reprojected network, or ``None`` if there was none.
        """
        # Local import: `branches` reaches `ugrid.dataset`, so a module-scope import here would
        # close the dataset -> spatial engine -> branches -> dataset cycle, as `_reproject_mesh`
        # does for `mesh1d`.
        from pyramids.netcdf.ugrid.branches import Network

        result = None
        if network is not None:
            new_geom_x, new_geom_y = transformer.transform(
                network.geom_x, network.geom_y
            )
            result = Network(
                branch_ids=network.branch_ids,
                geom_x=np.asarray(new_geom_x),
                geom_y=np.asarray(new_geom_y),
                vertices_per_branch=network.vertices_per_branch,
                edge_length=network.edge_length,
                crs=new_crs_wkt,
            )
        return result

    @staticmethod
    def _reproject_mesh(
        mesh: Any,
        transformer: Transformer,
        new_node_x: np.ndarray,
        new_node_y: np.ndarray,
    ) -> Any:
        """Rebuild ``mesh`` with reprojected coordinates, preserving its topology kind.

        A 2D mesh keeps its full face/edge connectivity and reprojects its face- and
        edge-centre coordinates when present; a 1D mesh (:class:`Mesh1d`) has only nodes and
        edges, so it reprojects the node coordinates alone and carries the edge connectivity --
        reaching for face coordinates there raised ``AttributeError`` (issue #1652). The edge
        midpoints of a 1D mesh are derived from the nodes on demand, so there is nothing else to
        reproject.
        """
        # Local import: `mesh1d` imports from `ugrid.dataset`, so importing it at module scope
        # here would close a cycle (dataset -> spatial engine -> mesh1d -> dataset).
        from pyramids.netcdf.ugrid.mesh1d import Mesh1d

        if isinstance(mesh, Mesh1d):
            result: Any = Mesh1d(
                node_x=new_node_x,
                node_y=new_node_y,
                edge_node_connectivity=mesh.edge_node_connectivity,
                directed=mesh.directed,
            )
        else:
            new_face_x = None
            new_face_y = None
            if mesh.has_face_coords:
                new_face_x, new_face_y = transformer.transform(mesh.face_x, mesh.face_y)

            new_edge_x = None
            new_edge_y = None
            if mesh.has_edge_coords:
                new_edge_x, new_edge_y = transformer.transform(mesh.edge_x, mesh.edge_y)

            result = Mesh2d(
                node_x=new_node_x,
                node_y=new_node_y,
                face_node_connectivity=mesh.face_node_connectivity,
                edge_node_connectivity=mesh.edge_node_connectivity,
                face_edge_connectivity=mesh.face_edge_connectivity,
                face_face_connectivity=mesh.face_face_connectivity,
                edge_face_connectivity=mesh.edge_face_connectivity,
                face_x=new_face_x,
                face_y=new_face_y,
                edge_x=new_edge_x,
                edge_y=new_edge_y,
            )
        return result

    def resample(
        self,
        freq: str,
        how: str = "mean",
        *,
        skipna: bool = True,
        q: float | None = None,
    ) -> MeshDataset:
        """Deprecated alias of `mesh.selection.resample`, removed in 0.100.0.

        Binning the time axis is not a spatial operation, and on `NetCDFBase` the member of this
        name changes the cell size. The mesh counterpart of that is :meth:`regrid`.

        Args:
            freq: A pandas offset alias naming the bin width.
            how: The statistic each bin is reduced with. Defaults to ``"mean"``.
            skipna: Skip the declared no-data value and NaN. Defaults to True.
            q: The quantile, required when ``how="quantile"``.

        Returns:
            MeshDataset: Whatever `mesh.selection.resample` returns.
        """
        warnings.warn(
            "`mesh.spatial.resample` is deprecated and will be removed in 0.100.0; use "
            "`mesh.selection.resample`, which bins the time axis the same way (#1923).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._ds.selection.resample(freq, how, skipna=skipna, q=q)

    def same_grid(self, other: MeshDataset, *, compare_crs: bool = True) -> bool:
        """Whether another mesh has exactly this one's elements, so the two combine directly.

        The mesh form of the raster `same_grid`: the same nodes at the same coordinates, joined
        the same way, in the same CRS. It is what :meth:`combine` and `merge` ask for before
        they run; :meth:`regrid` brings a variable onto another mesh.

        Args:
            other: The mesh to compare with.
            compare_crs: Also require the same CRS. Two meshes that declare none agree.

        Returns:
            bool: `True` when the meshes match.

        Raises:
            TypeError: `other` is not a mesh.

        Examples:
            - A shifted copy is another mesh:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> def mesh(shift):
                ...     return MeshDataset.from_arrays(
                ...         node_x=np.array([0.0, 1.0, 1.0]) + shift,
                ...         node_y=np.array([0.0, 0.0, 1.0]),
                ...         face_node_connectivity=np.array([[0, 1, 2]]),
                ...     )
                >>> mesh(0).spatial.same_grid(mesh(0)), mesh(0).spatial.same_grid(mesh(5))
                (True, False)

                ```
        """
        if not isinstance(other, _MeshFacades):
            raise TypeError(
                f"same_grid: expected another MeshDataset, got {type(other).__name__}."
            )
        same = self._ds._shares_mesh(other)  # type: ignore[arg-type]
        if same and compare_crs:
            same = bool(self._ds.crs == other.crs)  # type: ignore[attr-defined]
        return same

    @stamps_history()
    def wrap_longitude(self) -> MeshDataset:
        """Move a mesh from the 0/360 longitude frame to -180/180.

        No face is lost, split or resampled: each moves whole to the side the middle of its
        corners is on, so one that straddles the 180 line sticks out past it a little. A stored
        centre moves with its face. A node that both sides use
        is repeated, with its values, and the nodes at 0 and 360 become one, so the mesh is
        joined where it used to be cut. The faces keep their numbers.

        Returns:
            MeshDataset: The same data on the moved mesh.

        Raises:
            ValueError: The mesh is not in degrees, or no part of it lies past 180.

        Examples:
            - Four 90-degree squares round the globe:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.tile([0.0, 90.0, 180.0, 270.0, 360.0], 2),
                ...     node_y=np.repeat([0.0, 45.0], 5),
                ...     face_node_connectivity=np.array(
                ...         [[i, i + 1, i + 6, i + 5] for i in range(4)]
                ...     ),
                ...     data={"t": np.array([1.0, 2.0, 3.0, 4.0])},
                ... )
                >>> wrapped = mesh.spatial.wrap_longitude()
                >>> wrapped.total_bounds.tolist()
                [-180.0, 0.0, 180.0, 45.0]
                >>> wrapped.analysis.sample("t", [45.0, -135.0], [10.0, 10.0]).tolist()
                [1.0, 3.0]

                ```

        See Also:
            to_crs: Reproject the coordinates.
        """
        # A 1D network's edges are its elements, with no face to say which side they are on.
        mesh = self._ds._require_mesh2d("wrap_longitude")
        crs = self._ds.crs
        if crs is not None and not crs.is_geographic:
            raise ValueError(
                "wrap_longitude: the mesh is in a projected CRS, so its x is not a longitude. "
                "Reproject it first with `to_crs(4326)`."
            )
        west, east = float(mesh.node_x.min()), float(mesh.node_x.max())
        if not (east > 180.0 and west >= -180.0 and east - west <= 360.0 + 1e-6):
            raise ValueError(
                "wrap_longitude: expected longitudes in the 0/360 frame, some of them past "
                f"180; this mesh runs from {west:g} to {east:g}."
            )
        moved, node_source, edge_source = wrap_mesh_longitude(mesh)
        sources = {"node": node_source, "edge": edge_source}
        variables = {}
        for name, var in self._ds._data_variables.items():
            source = sources.get(var.location)
            variables[name] = (
                var
                if source is None
                else var.with_data(
                    var._take_elements(source),
                    active=var._element_sliced_active(source),
                )
            )
        return type(self._ds)(
            mesh=moved,
            data_variables=variables,
            global_attributes=self._ds._global_attributes,
            topology_info=self._ds._topology_info,
            crs_wkt=self._ds._crs_wkt,
            file_name=self._ds._file_name,
            # The faces keep their numbers, so what hangs off them still fits.
            volume_topology=self._ds._volume_topology,
            layer_coordinate=self._ds._layer_coordinate,
        )

    def regrid(
        self, target: Any, *, method: str = "overlap", variable_name: str | None = None
    ) -> Any:
        """Regrid a variable onto another mesh.

        Args:
            target: The destination ``MeshDataset`` (its mesh is the target).
            method: ``"overlap"`` (area-weighted mean), ``"conservative"`` (integral
                preserving), ``"centroid"`` or ``"barycentric"``. Defaults to ``"overlap"``.
            variable_name: The variable to regrid, or ``None`` for the only one.

        Returns:
            MeshDataset: ``target``'s mesh carrying the regridded variable.

        Raises:
            ValueError: An unknown ``method``; the variable does not sit on faces (only
                ``"face"`` source data is weighted); or ``variable_name`` is ``None`` while the
                dataset holds no variable or more than one.
        """
        # Regridding weights source faces onto target faces; a 1D mesh has none (#1652).
        mesh = self._ds._require_mesh2d("regridding onto another mesh (regrid)")
        var = self._ds._facade_variable("regrid", variable_name)
        regridder = _regrid.Regridder(
            mesh,
            target.mesh,
            method=method,
            source_location=var.location,
        )
        values = regridder.regrid(self._ds._gap_free(var))
        # A target element the source does not cover comes back NaN, so the regridded variable
        # has to declare NaN as its no-data value -- otherwise `to_file` writes those NaNs with
        # no `_FillValue` and a reader cannot tell them from data.
        return target.variables.with_variable(
            var.name, np.asarray(values), location="face", nodata=float("nan")
        )
