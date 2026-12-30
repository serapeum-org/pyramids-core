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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import shapely

from pyramids.base._deprecation import renamed_arguments
from pyramids.dataset.engines.vectorize import _Vector
from pyramids.feature import FeatureCollection
from pyramids.netcdf.ugrid import analysis as _analysis
from pyramids.netcdf.ugrid import graph as _graph
from pyramids.netcdf.ugrid import vector_ops as _vector_ops
from pyramids.netcdf.ugrid.engines._base import _MeshEngine
from pyramids.netcdf.ugrid.tracing import MeshFlow

if TYPE_CHECKING:
    from pyramids.netcdf.ugrid.dataset import MeshDataset
    from pyramids.netcdf.ugrid.models import MeshVariable


def _seconds(var: MeshVariable) -> np.typing.NDArray:
    """When each of a variable's steps holds, in seconds since the first.

    Args:
        var: The temporal variable, whose steps must be dated.

    Returns:
        np.ndarray: One value per step.

    Raises:
        ValueError: The steps are numbers, or carry no time at all. Their unit is unknown, and
            guessing seconds would scale every path by the mistake.
    """
    stamps = var.attributes.get("time_values")
    if stamps is None or len(stamps) != var.n_time_steps:
        stamps = []
    if len(stamps) and isinstance(stamps[0], np.datetime64):
        gaps = [(stamp - stamps[0]) / np.timedelta64(1, "s") for stamp in stamps]
    elif len(stamps) and hasattr(stamps[0], "isoformat"):
        gaps = [(stamp - stamps[0]).total_seconds() for stamp in stamps]
    else:
        raise ValueError(
            f"trace_particles: the steps of {var.name!r} are not dates, so when they hold is "
            "unknown; pass `times` in seconds."
        )
    return np.asarray(gaps, dtype="float64")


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

        A face is a polygon, a node a point and an edge a line, unless `geometry` asks for
        points.

        Args:
            variable_name: Data variable to include as a column. A gap reads as `NaN`, and a
                temporal variable gives its first step.
            location: Mesh location ("face", "node", or "edge").
            geometry: `"point"` for the centre of each element, `"polygon"` for the faces
                themselves, or `None` (the default) for the element's own shape.
            dropna: Leave out the rows where the variable has a gap.
            mask: Keep only the elements inside these features, which are reprojected when
                they declare another CRS.
            touch: With `mask`, keep the elements that merely touch it as well.
            crs: Declare this CRS on the result instead of the mesh's. It relabels and does not
                reproject; use `to_crs` for that. Warns when it replaces a different one.

        Returns:
            FeatureCollection: One row per element, indexed by its number in the mesh. It is a
            `geopandas.GeoDataFrame` with the pyramids methods added.

        Raises:
            ValueError: `location` or `geometry` is unknown, polygons are asked of nodes or
                edges, or `dropna` is set without a variable on `location`.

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
                data_dict[variable_name] = self._column(var, len(geometries))

        if dropna and variable_name not in data_dict:
            raise ValueError(
                f"to_geodataframe: dropna=True needs a variable located on the {location}s."
            )
        gdf = gpd.GeoDataFrame(data_dict, geometry=geometries, crs=self._ds.crs)
        if dropna:
            gdf = gdf[gdf[variable_name].notna()]
        if mask is not None:
            gdf = self._rows_inside(gdf, mask, touch)
        if crs is not None:
            gdf = _Vector._relabel_crs(gdf, crs, stacklevel=3)
        return FeatureCollection(gdf)

    def _column(self, var: MeshVariable, length: int) -> np.ndarray:
        """The values of a variable as a table column, with `NaN` for the gaps.

        Args:
            var: The variable to tabulate.
            length: How many rows the table has.

        Returns:
            np.ndarray: One value per row: the first step of a temporal variable, and `NaN`
            throughout for a variable with no readable data, since pandas takes no scalar
            `None` as a column.
        """
        if var.has_time:
            # The windowed read pulls one step instead of loading them all (#982).
            values = var._read_time_window(0, None) if var.has_data_source else None
        else:
            values = var.data
        if values is None:
            column = np.full(length, np.nan)
        else:
            column = np.asarray(self._ds._gap_free(var, values))
        return column

    @staticmethod
    def _rows_inside(
        table: gpd.GeoDataFrame, mask: gpd.GeoDataFrame, touch: bool
    ) -> gpd.GeoDataFrame:
        """The rows of a table inside some features, or touching them with `touch`."""
        outline = _vector_ops.in_mesh_crs(mask, table.crs).union_all()
        return table[table.intersects(outline) if touch else table.within(outline)]

    def _element_geometries(self, location: str, geometry: str | None) -> list:
        """The geometry of every element at a location, as itself or as its centre.

        Args:
            location: Mesh location ("face", "node", or "edge").
            geometry: `"point"`, `"polygon"` or `None`.

        Returns:
            list: One shapely geometry per element.

        Raises:
            ValueError: `geometry` is unknown, or asks for polygons away from the faces.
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
                `levels` until 0.91.0; the old name still works as a keyword, with a warning.
            variable_name: Variable to contour (default: the only one).
            interval: The spacing between levels, instead of `fixed_levels`. Ten levels are
                spread over the values when neither is given.
            base: The level `interval` is anchored to.
            attribute: The column holding the level. With `polygonize` the band is written to
                `<attribute>_min` and `<attribute>_max`.
            polygonize: Fill the bands between successive levels instead of tracing lines.

        Returns:
            FeatureCollection: One feature per contour or patch, in the mesh CRS. It is a
            `geopandas.GeoDataFrame` with the pyramids methods added.

        Raises:
            ValueError: Both `fixed_levels` and `interval` are given, `interval` is not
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
    ) -> MeshDataset:
        """Label connected groups of faces whose values fall in a range (#1379).

        The value-aware sibling of :meth:`MeshDataset.topology.connected_components`, and the mesh counterpart of
        the raster `cluster`. :meth:`MeshDataset.topology.connected_components` labels by **topology alone**, so
        it cannot answer "which separate pools of flooded cells are there"; this restricts the
        face adjacency to the faces inside the range before labelling.

        Faces outside the range — and no-data faces, which cannot be inside one — are labelled
        `0`, so a label is truthy exactly when the face belongs to a cluster. Clusters are
        numbered `1..k`.

        Args:
            lower_bound: Inclusive lower bound. Named `lower` until 0.91.0; the old name
                still works as a keyword, with a warning.
            upper_bound: Inclusive upper bound. Named `upper` until 0.91.0, on the same terms.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset whose variable carries the per-face cluster labels.

        Raises:
            ValueError: The variable is not one value per face (select a step first).

        Examples:
            - One flooded face and one dry one:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, 0.0])},
                ...     epsg=32631,
                ... )
                >>> mesh.vector.cluster(0.1, 10.0)["depth"].data.tolist()
                [1, 0]

                ```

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

    def trace_streamlines(
        self,
        u: str,
        v: str,
        *,
        seeds: int | FeatureCollection | gpd.GeoDataFrame = 200,
        duration: float,
        step: float | None = None,
        rng: int | None = None,
        time_index: int = 0,
    ) -> FeatureCollection:
        """Trace the path a parcel takes through a steady flow on the mesh.

        The mesh form of the raster `trace_streamlines`, run by the same fourth-order
        Runge-Kutta scheme. The components are interpolated between the nodes of each face; a
        face variable is averaged onto the nodes first. A path ends where it leaves the mesh or
        meets a face without data, and keeps the vertices it had. One that cannot take a first
        step is dropped.

        On a geographic CRS the components become degrees at each parcel's own latitude, on the
        ellipsoid. On a projected one they are applied in the CRS's own units, without its
        point scale factor.

        Args:
            u: The variable holding the eastward component, in metres per second.
            v: The variable holding the northward component, at the same location as `u`.
            seeds: Where the paths start: point features, reprojected when they declare another
                CRS, a `DataFrame` with `x` and `y` columns, or how many to place at random in
                the centres of faces that hold data.
            duration: How long to follow each parcel, in seconds.
            step: Seconds between vertices. `None` lets a parcel cross at most about half a face
                at a time, going by all but the smallest faces.
            rng: Seed for the random starts, so a call can be repeated.
            time_index: The step read from temporal variables. Defaults to the first.

        Returns:
            FeatureCollection: One `LineString` per path in the mesh CRS, with a `timestamps`
            column holding the seconds since the path started, one per vertex.

        Raises:
            KeyError: `u` or `v` is not a variable of this mesh.
            ValueError: `duration`, `step` or a count of `seeds` is not positive; `u` and `v`
                are not both on the faces or both on the nodes; the mesh has no CRS or no face
                holding both components; or `step` would need more than 20,000 steps.

        Examples:
            - Ten minutes in an eastward flow of 1 m/s:
                ```python
                >>> import numpy as np
                >>> import pandas as pd
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1000.0, 1000.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1000.0, 1000.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"u": np.ones(2), "v": np.zeros(2)},
                ...     epsg=32631,
                ... )
                >>> start = pd.DataFrame({"x": [100.0], "y": [500.0]})
                >>> path = mesh.vector.trace_streamlines("u", "v", seeds=start, duration=600.0)
                >>> [round(value) for value in path.geometry.iloc[0].coords[-1]]
                [700, 500]

                ```

        See Also:
            trace_particles: Follow a flow that changes in time.
            pyramids.netcdf.ugrid.engines.glyph._MeshGlyph.plot_vector_field: Draw the same
                pair as arrows.
        """
        if duration <= 0:
            raise ValueError(f"duration must be positive, got {duration!r}.")
        flow = self._flow("trace_streamlines", u, v, None, time_index)
        return self._traced("trace_streamlines", flow, seeds, duration, step, rng)

    def trace_particles(
        self,
        u: str,
        v: str,
        times: Sequence[float] | None = None,
        *,
        seeds: int | FeatureCollection | gpd.GeoDataFrame = 200,
        duration: float,
        step: float | None = None,
        rng: int | None = None,
    ) -> FeatureCollection:
        """Trace the path a particle takes through a flow that changes in time.

        As :meth:`trace_streamlines`, with the components also interpolated between the time
        steps either side of each moment. A path ends as well where the steps run out. A mesh
        that closes the globe is not joined across its cut: a path stops there.

        Args:
            u: The temporal variable holding the eastward component, in metres per second.
            v: The temporal variable holding the northward component, with the same steps and
                location as `u`.
            times: When each step holds, in seconds, ascending. `None` reads it from the dates
                of `u`.
            seeds: Where the paths start, as on :meth:`trace_streamlines`.
            duration: How long to follow each parcel, in seconds. A negative value starts at the
                last step and follows the flow backwards, to show where something came from.
            step: Seconds between vertices, as on :meth:`trace_streamlines`.
            rng: Seed for the random starts, so a call can be repeated.

        Returns:
            FeatureCollection: As :meth:`trace_streamlines`, with negative `timestamps` when
            tracing backwards.

        Raises:
            KeyError: `u` or `v` is not a variable of this mesh.
            ValueError: `duration` is zero; `u` and `v` are not temporal, or differ in their
                steps or location; `times` is left out and the steps are not dates; `times` does
                not ascend or does not fit the steps; or as on :meth:`trace_streamlines`.

        Examples:
            - A flow growing from 0 to 2 m/s in 600 s carries a parcel 600 m:
                ```python
                >>> import numpy as np
                >>> import pandas as pd
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1000.0, 1000.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1000.0, 1000.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"u": np.array([[0.0, 0.0], [2.0, 2.0]]), "v": np.zeros((2, 2))},
                ...     data_locations={"u": "face", "v": "face"},
                ...     epsg=32631,
                ... )
                >>> start = pd.DataFrame({"x": [100.0], "y": [500.0]})
                >>> path = mesh.vector.trace_particles(
                ...     "u", "v", [0.0, 600.0], seeds=start, duration=600.0
                ... )
                >>> [round(value) for value in path.geometry.iloc[0].coords[-1]]
                [700, 500]

                ```

        See Also:
            trace_streamlines: Follow a steady flow, one time step of the same variables.
        """
        if duration == 0:
            raise ValueError(
                "duration must be non-zero; a negative value traces the flow backwards."
            )
        first = self._ds._facade_variable("trace_particles", u)
        if not first.has_time or (first.n_time_steps or 0) < 2:
            raise ValueError(
                f"trace_particles: a changing flow needs at least two time steps, and {u!r} "
                "has fewer; use trace_streamlines for a steady flow."
            )
        moments = _seconds(first) if times is None else np.asarray(times, dtype=float)
        if moments.shape != (first.n_time_steps,) or not np.all(np.diff(moments) > 0):
            raise ValueError(
                f"trace_particles: `times` needs {first.n_time_steps} ascending values, one "
                f"per step; got {moments.tolist()}."
            )
        flow = self._flow("trace_particles", u, v, moments, 0)
        return self._traced("trace_particles", flow, seeds, duration, step, rng)

    def _flow(
        self,
        operation: str,
        u: str,
        v: str,
        times: np.ndarray | None,
        time_index: int,
    ) -> MeshFlow:
        """Read two variables as the flow a tracer follows.

        Args:
            operation: The calling method's name, for the messages.
            u: The eastward variable.
            v: The northward variable.
            times: When every step holds, or `None` to read the one at `time_index`.
            time_index: The step of a steady flow.

        Returns:
            MeshFlow: The flow.

        Raises:
            ValueError: The mesh has no CRS, or the variables do not pair up on its faces or
                nodes.
        """
        # A path crosses faces; a 1D mesh has none (#1652).
        mesh = self._ds._require_mesh2d(operation)
        if self._ds.crs is None:
            raise ValueError(
                f"{operation} needs a CRS to convert metres per second into ground movement; "
                "this mesh declares none."
            )
        parts, locations = [], []
        for name in (u, v):
            var = self._ds._facade_variable(operation, name)
            locations.append(var.location)
            if times is None:
                _, values = self._ds._element_values(name, time_index)
                parts.append(values[None, :])
            else:
                values = self._ds._gap_free(var)
                if var.has_time:
                    values = np.moveaxis(values, var.time_axis_index, 0)
                parts.append(np.asarray(values, dtype="float64"))
        if locations[0] != locations[1] or locations[0] not in ("face", "node"):
            raise ValueError(
                f"{operation}: {u!r} and {v!r} must both be on the faces or both on the "
                f"nodes; they are on the {locations[0]}s and the {locations[1]}s."
            )
        shapes = [part.shape for part in parts]
        if shapes[0] != shapes[1] or parts[0].ndim != 2:
            raise ValueError(
                f"{operation}: {u!r} and {v!r} need the same steps, one value per element; "
                f"got shapes {shapes[0]} and {shapes[1]}."
            )
        moments = np.zeros(1) if times is None else times
        return MeshFlow(mesh, parts[0], parts[1], locations[0], moments, self._ds.crs)

    def _traced(
        self,
        operation: str,
        flow: MeshFlow,
        seeds: Any,
        duration: float,
        step: float | None,
        rng: int | None,
    ) -> FeatureCollection:
        """Place the starts and follow them.

        Args:
            operation: The calling method's name, for the messages.
            flow: The flow to follow.
            seeds: A table of points, or how many random starts to place.
            duration: Seconds to follow each parcel, either sign.
            step: Seconds between vertices, or `None`.
            rng: Seed for the random starts.

        Returns:
            FeatureCollection: The paths.

        Raises:
            ValueError: `step` or a count of `seeds` is not positive.
        """
        if step is not None and step <= 0:
            raise ValueError(f"step must be positive, got {step!r}.")
        if isinstance(seeds, (int, np.integer)):
            if seeds <= 0:
                raise ValueError(f"seeds must be a positive count, got {seeds!r}.")
            x, y = flow.random_starts(int(seeds), rng)
        else:
            x, y = self._ds._point_coordinates(operation, "seeds", seeds)
        return flow.trace(x, y, duration, step)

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
        exactly one row. If the mesh has no CRS (:attr:`MeshDataset.crs` is `None`) the output carries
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
            geometry=self._ds._mesh._node_points(),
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
