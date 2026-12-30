"""Following a flow across a mesh: the velocity a path reads, and the paths themselves.

The integration is the one that a raster uses (:func:`pyramids.base._tracing._integrate_paths`),
which asks for a velocity at a position and a moment. What a mesh has to supply is that reading:
the triangle a point is in, and the components interpolated between its three nodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from geopandas import GeoDataFrame
from pyproj import CRS

from pyramids.base._tracing import _MAX_STEPS, _integrate_paths, _time_bracket
from pyramids.base.geodesy import metres_per_degree
from pyramids.feature import FeatureCollection
from pyramids.feature.geometry import _paths_to_geometry
from pyramids.netcdf.ugrid.analysis import _face_values_to_nodes
from pyramids.netcdf.ugrid.mesh import Mesh2d


class MeshFlow:
    """A pair of velocity components on a mesh, readable anywhere at any moment it covers.

    Args:
        mesh: The mesh the components sit on.
        u: The eastward component, `(n_step, n_element)`, a gap as NaN.
        v: The northward component, alike.
        location: `"face"` or `"node"`, where both components sit.
        times: When each step holds, in seconds, ascending. One step is a steady flow.
        crs: The CRS of the mesh coordinates.

    Raises:
        ValueError: No triangle of the mesh holds both components at every step.
    """

    def __init__(
        self,
        mesh: Mesh2d,
        u: np.ndarray,
        v: np.ndarray,
        location: str,
        times: np.ndarray,
        crs: CRS,
    ) -> None:
        self.crs = crs
        self.times = times
        self._triangles = mesh.fan_triangles
        # Fans are laid out face after face, a face of `k` nodes giving `k - 2` triangles.
        per_face = np.maximum(mesh.face_node_connectivity.nodes_per_element() - 2, 0)
        self._face = np.repeat(np.arange(mesh.n_face), per_face)
        flowing = np.isfinite(u).all(axis=0) & np.isfinite(v).all(axis=0)
        if location == "face":
            held = flowing[self._face]
            u, v = (
                np.stack([_face_values_to_nodes(mesh, s, skip_gaps=True) for s in c])
                for c in (np.where(flowing, u, np.nan), np.where(flowing, v, np.nan))
            )
        else:
            held = flowing[self._triangles].all(axis=1)
        if not held.any():
            raise ValueError(
                "tracing: no part of the mesh holds both components, so there is nothing to "
                "trace."
            )
        self._triangles, self._face = self._triangles[held], self._face[held]
        self._u, self._v = u, v
        self._x = mesh.node_x[self._triangles]
        self._y = mesh.node_y[self._triangles]
        self._tree = shapely.STRtree(
            shapely.polygons(np.stack([self._x, self._y], axis=-1))
        )
        self._last = np.empty(0, dtype=np.intp)
        self._mesh = mesh
        self._geographic = crs.is_geographic
        if self._geographic:
            ellipsoid: Any = crs.ellipsoid
            self._axis = ellipsoid.semi_major_metre
            self._flatness = 1.0 - (ellipsoid.semi_minor_metre / self._axis) ** 2
        else:
            self._metres = float(crs.axis_info[0].unit_conversion_factor)
        # `_integrate_paths` adds up its steps, whose rounding grows with the moment itself, so
        # the last one can land a hair past the end. That is not a step out of the flow.
        reach = max(1.0, *np.abs(times[[0, -1]]))
        self._slack = 1e-9 * float(reach)

    def _to_crs_units(
        self, east: np.ndarray, north: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Turn metres per second into CRS units per second at the given y."""
        if self._geographic:
            per_lon, per_lat = metres_per_degree(y, self._axis, self._flatness)
            # At a pole a degree of longitude has no length, and any eastward speed would be
            # an endless number of them.
            per_lon = np.where(np.abs(per_lon) < 1e-6, np.inf, per_lon)
            moved = (east / per_lon, north / per_lat)
        else:
            moved = (east / self._metres, north / self._metres)
        return moved

    def velocity(
        self, x: np.ndarray, y: np.ndarray, moment: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The components at some positions and one moment, in CRS units per second.

        Args:
            x: The x coordinates.
            y: The y coordinates.
            moment: The time, in the seconds of `times`. A steady flow ignores it.

        Returns:
            tuple: The two components, and whether each position could be read. It cannot off
            the mesh, in a face with a gap, or outside the time the flow covers.
        """
        east, north = np.zeros(x.shape), np.zeros(x.shape)
        inside = np.zeros(x.shape, dtype=bool)
        steady = self.times.size == 1
        covered = steady or (
            self.times[0] - self._slack <= moment <= self.times[-1] + self._slack
        )
        point, triangle = self._locate(x, y) if covered else (np.empty(0, int),) * 2
        if point.size:
            weights = self._weights(triangle, x[point], y[point])
            nodes = self._triangles[triangle]
            low, high, along = (
                (0, 0, 0.0) if steady else _time_bracket(self.times, moment)
            )
            read_u, read_v = (
                (
                    ((1.0 - along) * part[low][nodes] + along * part[high][nodes])
                    * weights
                ).sum(axis=1)
                for part in (self._u, self._v)
            )
            east[point], north[point] = self._to_crs_units(read_u, read_v, y[point])
            inside[point] = True
        return east, north, inside

    def _locate(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The triangle each position is in.

        A parcel rarely leaves its triangle between two readings, so the one it was last found
        in is tried first and only the parcels that left theirs are looked up.

        Args:
            x: The x coordinates.
            y: The y coordinates.

        Returns:
            tuple: The indices of the positions that are in a triangle, and their triangles.
        """
        if self._last.size != x.size:
            self._last = np.full(x.size, -1, dtype=np.intp)
        found = np.where(np.isfinite(x) & np.isfinite(y), self._last, -1)
        tried = np.flatnonzero(found >= 0)
        if tried.size:
            weights = self._weights(found[tried], x[tried], y[tried])
            found[tried[(weights < 0.0).any(axis=1)]] = -1
        lost = np.flatnonzero((found < 0) & np.isfinite(x) & np.isfinite(y))
        if lost.size:
            point, triangle = self._tree.query(
                shapely.points(x[lost], y[lost]), predicate="intersects"
            )
            # On a shared side a point meets two triangles, which agree there; take the first.
            point, first = np.unique(point, return_index=True)
            found[lost[point]] = triangle[first]
        self._last = np.where(found >= 0, found, self._last)
        inside = np.flatnonzero(found >= 0)
        return inside, found[inside]

    def _weights(
        self, triangle: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """How much each of a triangle's three nodes counts at a point inside it."""
        (x0, x1, x2), (y0, y1, y2) = self._x[triangle].T, self._y[triangle].T
        area = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        first = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / area
        second = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / area
        return np.column_stack([first, second, 1.0 - first - second])

    def usual_step(self, duration: float) -> float:
        """The seconds in which a parcel crosses at most about half a face, almost anywhere.

        Face sizes in one mesh span orders of magnitude, so the smallest face would set the pace
        for every parcel: on a real 8,355-face mesh it asked for five times the steps the other
        95 % need, for the same paths. The fastest crossings of all, one in twenty, are left out.
        """
        speed = np.hypot(self._u, self._v).max(axis=0)[self._triangles].max(axis=1)
        faces = self._mesh.face_areas[self._face]
        if self._geographic:
            per_lon, per_lat = metres_per_degree(
                self._y.mean(axis=1), self._axis, self._flatness
            )
            size = np.sqrt(faces * per_lon * per_lat)
        else:
            size = np.sqrt(faces) * self._metres
        moving = (speed > 0) & (size > 0)
        if moving.any():
            step = float(np.percentile(0.5 * size[moving] / speed[moving], 5))
        else:
            step = duration
        return step

    def random_starts(
        self, count: int, rng: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The centres of some faces that hold data, drawn at random without repeats."""
        faces = np.unique(self._face)
        picked = np.random.default_rng(rng).choice(
            faces, size=min(count, faces.size), replace=False
        )
        x, y = self._mesh.face_centroids
        return x[picked], y[picked]

    def trace(
        self,
        x: np.ndarray,
        y: np.ndarray,
        duration: float,
        step: float | None,
    ) -> FeatureCollection:
        """Follow every start for some seconds, backwards when `duration` is negative.

        Args:
            x: Starting x coordinates.
            y: Starting y coordinates.
            duration: Seconds to follow each parcel.
            step: Seconds between vertices, or `None` to choose one from the mesh and the flow.

        Returns:
            FeatureCollection: One line per path, with a `timestamps` column.

        Raises:
            ValueError: `step` would need more steps than one call integrates.
        """
        wanted = self.usual_step(abs(duration)) if step is None else step
        count = max(1, int(np.ceil(abs(duration) / wanted)))
        if count > _MAX_STEPS:
            if step is not None:
                raise ValueError(
                    f"step={step!r} over duration={duration!r} would need {count} steps, "
                    f"more than the {_MAX_STEPS} this method integrates; pass a larger step."
                )
            # One tiny or very fast face sets the chosen step for every parcel. The caller
            # asked for none in particular, so coarsen it rather than refuse.
            count = _MAX_STEPS
        seconds = duration / count
        start = float(self.times[0] if duration > 0 else self.times[-1])
        tracks = _integrate_paths(self.velocity, x, y, count, seconds, start_time=start)
        lines, stamps = _paths_to_geometry(*tracks, seconds)
        return FeatureCollection(
            GeoDataFrame({"timestamps": stamps}, geometry=lines, crs=self.crs)
        )
