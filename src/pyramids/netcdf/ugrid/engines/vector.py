"""Vector engine for :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` (``mesh.vector``).

Owns the vector hand-off family -- turning a mesh and its values into vector geometry:
``to_geodataframe`` / ``to_feature_collection`` (the mesh as points/lines/polygons), ``contour``
(iso-lines), ``cluster`` (value-aware connected regions), ``polygonize`` (dissolve equal-valued
faces), and the Voronoi pair ``voronoi`` / ``voronoi_polygons`` (the node tessellation, raw and
as a vector layer). Mirrors the raster ``Dataset`` vectorisation surface; the per-method maths
live in :mod:`pyramids.netcdf.ugrid.analysis`, :mod:`~pyramids.netcdf.ugrid.graph` and
:mod:`~pyramids.netcdf.ugrid.vector_ops`.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import shapely

from pyramids.base._deprecation import renamed_arguments
from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid import analysis as _analysis
from pyramids.netcdf.ugrid import graph as _graph
from pyramids.netcdf.ugrid import vector_ops as _vector_ops
from pyramids.netcdf.ugrid.engines._base import _MeshEngine


class _MeshVector(_MeshEngine):
    """Vector hand-off for a mesh: geodataframe/feature-collection, contour, cluster, voronoi."""

    __slots__ = ()

    def to_geodataframe(
        self,
        variable_name: str | None = None,
        location: str = "face",
        *,
        geometry: str | None = None,
        dropna: bool = False,
        mask: gpd.GeoDataFrame | None = None,
        touch: bool = True,
        crs: Any = None,
    ) -> FeatureCollection:
        """Convert the mesh to a table with one row per face, node or edge.

        A face is a polygon, a node a point and an edge a line, unless ``geometry`` asks for
        points.

        Args:
            variable_name: Data variable to include as a column. A gap reads as ``NaN``, and a
                temporal variable gives its first step.
            location: Mesh location ("face", "node", or "edge").
            geometry: ``"point"`` for the centre of each element, ``"polygon"`` for the faces
                themselves, or ``None`` (the default) for the element's own shape.
            dropna: Leave out the rows where the variable has a gap.
            mask: Keep only the elements inside these features, which are reprojected when
                they declare another CRS.
            touch: With ``mask``, keep the elements that merely touch it as well.
            crs: Declare this CRS on the result instead of the mesh's. It relabels and does not
                reproject; use ``to_crs`` for that.

        Returns:
            FeatureCollection: One row per element, indexed by its number in the mesh. It is a
            ``geopandas.GeoDataFrame`` with the pyramids methods added.

        Raises:
            ValueError: ``location`` or ``geometry`` is unknown, polygons are asked of nodes or
                edges, or ``dropna`` is set without a variable on ``location``.

        Examples:
            - The centres of the faces that hold data:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([np.nan, 7.0])},
                ... )
                >>> table = mesh.vector.to_geodataframe("depth", geometry="point", dropna=True)
                >>> table["depth"].to_dict(), table.geometry.iloc[0].wkt
                ({1: 7.0}, 'POINT (1.5 0.5)')

                ```
        """
        geometries = self._element_geometries(location, geometry)

        data_dict: dict[str, Any] = {}
        if variable_name is not None:
            var = self._ds[variable_name]
            if var.location == location:
                # For a temporal variable only the first step is tabulated; the windowed read
                # pulls just that slab instead of loading every step to slice `[0]` (#982).
                # `has_data_source` keeps a variable with no readable data to the `None` branch
                # below (checked without forcing a load — review L3).
                if var.has_time:
                    var_data = (
                        var._read_time_window(0, None) if var.has_data_source else None
                    )
                else:
                    var_data = var.data
                # A variable with no readable data becomes a length-correct null column rather than
                # raising — pandas rejects a scalar `None` column ("must pass an index") (review L3).
                if var_data is None:
                    var_data = np.full(len(geometries), np.nan)
                else:
                    var_data = self._ds._gap_free(var, var_data)
                data_dict[variable_name] = var_data

        if dropna and variable_name not in data_dict:
            raise ValueError(
                f"to_geodataframe: dropna=True needs a variable located on the {location}s."
            )
        gdf = gpd.GeoDataFrame(data_dict, geometry=geometries, crs=self._ds.crs)
        if dropna:
            gdf = gdf[gdf[variable_name].notna()]
        if mask is not None:
            region = mask
            if region.crs is not None and gdf.crs is not None:
                region = region.to_crs(gdf.crs)
            outline = region.union_all()
            gdf = gdf[gdf.intersects(outline) if touch else gdf.within(outline)]
        if crs is not None:
            gdf = gdf.set_crs(crs, allow_override=True)
        return FeatureCollection(gdf)

    def _element_geometries(self, location: str, geometry: str | None) -> list:
        """The geometry of every element at a location, as itself or as its centre.

        Args:
            location: Mesh location ("face", "node", or "edge").
            geometry: ``"point"``, ``"polygon"`` or ``None``.

        Returns:
            list: One shapely geometry per element.

        Raises:
            ValueError: ``geometry`` is unknown, or asks for polygons away from the faces.
        """
        if geometry not in (None, "point", "polygon"):
            raise ValueError(
                f"to_geodataframe: geometry must be 'point' or 'polygon', got {geometry!r}."
            )
        if geometry == "polygon" and location != "face":
            raise ValueError(
                f"to_geodataframe: only the faces are polygons, not the {location}s."
            )
        if geometry == "point" and location == "face":
            shapes = list(shapely.points(*self._ds.mesh.face_centroids))
        else:
            shapes = self._ds._build_geometries(location)
            if geometry == "point" and location == "edge":
                shapes = list(shapely.centroid(shapes))
        return shapes

    def to_feature_collection(
        self,
        variable_name: str | None = None,
        location: str = "face",
    ) -> FeatureCollection:
        """Convert mesh to a pyramids FeatureCollection.

        Args:
            variable_name: Optional data variable to include.
            location: Mesh location ("face", "node", or "edge").

        Returns:
            pyramids FeatureCollection.
        """
        return self.to_geodataframe(variable_name, location)

    @renamed_arguments("0.100.0", levels="fixed_levels")
    def contour(
        self,
        fixed_levels: Any = None,
        variable_name: str | None = None,
        *,
        interval: float | None = None,
        base: float = 0.0,
        attribute: str = "level",
        polygonize: bool = False,
    ) -> FeatureCollection:
        """Trace the contours of a face or node variable, as lines or as filled bands.

        A face without data is left out, so no contour runs through a gap.

        Args:
            fixed_levels: The levels to trace, or how many to spread over the values. Named
                ``levels`` until 0.91.0; the old name still works as a keyword, with a warning.
            variable_name: Variable to contour (default: the only one).
            interval: The spacing between levels, instead of ``fixed_levels``. Ten levels are
                spread over the values when neither is given.
            base: The level ``interval`` is anchored to.
            attribute: The column holding the level. With ``polygonize`` the band is written to
                ``<attribute>_min`` and ``<attribute>_max``.
            polygonize: Fill the bands between successive levels instead of tracing lines.

        Returns:
            FeatureCollection: One feature per contour or patch, in the mesh CRS. It is a
            ``geopandas.GeoDataFrame`` with the pyramids methods added.

        Raises:
            ValueError: Both ``fixed_levels`` and ``interval`` are given, ``interval`` is not
                positive, the variable holds no data, or it has more than one time step (select
                a single step first).

        See Also:
            plot_histogram: Distribution of the same variable as a
                histogram.

        """
        # Contouring triangulates the faces; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("contour")
        var = self._ds._facade_variable("contour", variable_name)
        data = np.asarray(var.data)
        if data.ndim > 1:
            raise ValueError(
                "contour requires a single time step; select a time "
                "step first to reduce temporal data to 1-D."
            )
        if interval is not None and fixed_levels is not None:
            raise ValueError("contour: give `fixed_levels` or `interval`, not both.")
        values = self._ds._gap_free(var)
        if interval is not None:
            fixed_levels = _analysis.contour_levels(
                values, interval, base, around=polygonize
            )
        trace = _analysis.contour_bands if polygonize else _analysis.contour_lines
        return FeatureCollection(
            trace(
                mesh,
                values,
                fixed_levels,
                var.location,
                crs=self._ds.crs,
                attribute=attribute,
            )
        )

    @renamed_arguments("0.100.0", lower="lower_bound", upper="upper_bound")
    def cluster(
        self,
        lower_bound: float,
        upper_bound: float,
        variable_name: str | None = None,
    ) -> Any:
        """Label connected groups of faces whose values fall in a range (#1379).

        The value-aware sibling of :meth:`connected_components`, and the mesh counterpart of
        the raster ``cluster``. :meth:`connected_components` labels by **topology alone**, so
        it cannot answer "which separate pools of flooded cells are there"; this restricts the
        face adjacency to the faces inside the range before labelling.

        Faces outside the range — and no-data faces, which cannot be inside one — are labelled
        ``0``, so a label is truthy exactly when the face belongs to a cluster. Clusters are
        numbered ``1..k``.

        Args:
            lower_bound: Inclusive lower bound. Named ``lower`` until 0.91.0; the old name
                still works as a keyword, with a warning.
            upper_bound: Inclusive upper bound. Named ``upper`` until 0.91.0, on the same terms.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset whose variable carries the per-face cluster labels.

        Raises:
            ValueError: The variable is not one value per face (select a step first).

        See Also:
            connected_components: Topology-only labelling, ignoring values.
            footprint: The dissolved outline of the faces carrying valid values.
        """
        # Clustering restricts the face adjacency to in-range faces; a 1D mesh has none (#1652).
        mesh = self._ds._require_mesh2d("cluster")
        var = self._ds._facade_variable("cluster", variable_name)
        labels = _graph.value_clusters(
            mesh,
            np.asarray(var.data),
            lower_bound,
            upper_bound,
            var.nodata,
        )
        return self._ds._rewrap(var, labels, nodata=None)

    def voronoi(self) -> Any:
        """The Voronoi tesselation of the mesh nodes (the mesh dual).

        Returns:
            scipy.spatial.Voronoi: The tesselation.
        """
        # The Voronoi dual is a surface construct; refuse a 1D mesh cleanly (#1652).
        mesh = self._ds._require_mesh2d("voronoi")
        return _graph.voronoi(mesh)

    def voronoi_polygons(
        self, *, clip: FeatureCollection | None = None
    ) -> FeatureCollection:
        """Voronoi (Thiessen) cells of the mesh nodes as a vector `FeatureCollection`.

        The file-serializable counterpart of :meth:`voronoi`, which returns a bare
        :class:`scipy.spatial.Voronoi` with no geospatial form. This returns the Thiessen
        (Voronoi) cells of the mesh nodes as polygons in the mesh CRS, so unlike the raw
        tessellation it can be written with :meth:`FeatureCollection.to_file` and wrapped as a
        CLI verb.

        The cells come from :meth:`FeatureCollection.voronoi`, so the outer (unbounded) cells
        are bounded to an envelope by default; pass `clip` to intersect every cell with a
        boundary instead (e.g. the mesh domain). Each cell carries a `node` column with the
        index of the node it belongs to.

        One cell per **distinct** node: coincident nodes, and cells emptied by `clip`, are
        dropped, so the result can have fewer rows than the mesh has nodes -- use the `node`
        column, not row position, to map a cell back to its node. A `clip` boundary that
        splits one cell into disjoint pieces yields several rows that share a single `node`
        value, so with such a `clip` the result can instead have *more* rows than nodes and
        `node` is not unique; without `clip` (or with a convex one) each surviving node has
        exactly one row. If the mesh has no CRS (:attr:`crs` is `None`) the output carries
        none either.

        Args:
            clip: A boundary `FeatureCollection` each cell is intersected with, or `None` for
                shapely's default bounded cells.

        Returns:
            FeatureCollection: One polygon per surviving node cell, in the mesh CRS, each
            carrying a `node` column with its source node index.

        Raises:
            InvalidGeometryError: Fewer than two distinct nodes with finite coordinates.

        Examples:
            - Tessellate a four-node mesh and inspect the cells:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     epsg=4326,
                ... )
                >>> cells = mesh.vector.voronoi_polygons()
                >>> len(cells)
                4
                >>> sorted(set(cells.geometry.geom_type))
                ['Polygon']
                >>> cells.epsg
                4326

                ```

        See Also:
            voronoi: The low-level `scipy.spatial.Voronoi` primitive this builds on.
        """
        # The Thiessen tessellation is the mesh's surface dual; refuse a 1D mesh cleanly (#1652).
        self._ds._require_mesh2d("voronoi_polygons")
        node_index = np.arange(self._ds._mesh.node_x.size)
        nodes = gpd.GeoDataFrame(
            {"node": node_index},
            geometry=list(shapely.points(self._ds._mesh.node_x, self._ds._mesh.node_y)),
            crs=self._ds.crs,
        )
        # Carry the source node index onto each cell (`values="node"`), so a caller can map a
        # surviving cell back to its node -- positional alignment is NOT safe, because the
        # tessellation drops coincident nodes and any cell emptied by `clip`.
        return FeatureCollection(nodes).voronoi(values="node", clip=clip)

    def polygonize(
        self, variable_name: str | None = None, *, decimals: int | None = None
    ) -> Any:
        """Dissolve adjacent faces of equal value into polygons.

        Args:
            variable_name: The face variable to dissolve by, or ``None`` for the only one.
            decimals: Round to this many decimals before grouping, for approximate equality.

        Returns:
            geopandas.GeoDataFrame: One row per merged region, with its value and geometry.
        """
        # Polygonising dissolves adjacent equal-valued faces; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("polygonize")
        var = self._ds._facade_variable("polygonize", variable_name)
        return _vector_ops.polygonize(
            mesh,
            self._ds._gap_free(var),
            decimals=decimals,
            crs=self._ds.crs,
        )
