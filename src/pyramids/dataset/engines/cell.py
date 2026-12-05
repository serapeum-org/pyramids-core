"""Cell engine.

Owns the Cell family of operations on a Dataset. Accessed as
``ds.cell``; the Dataset exposes same-named facade methods so
``ds.<method>(...)`` and ``ds.cell.<method>(...)`` are equivalent.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, cast

import geopandas as gpd
import numpy as np
from geopandas.geodataframe import GeoDataFrame
from hpc.indexing import get_indices2
from pandas import DataFrame
from pyproj import CRS

from pyramids.base.crs import crs_from_user_input, crs_spec, require_crs_spec
from pyramids.base.geodesy import _area_scale
from pyramids.dataset.engines._base import _Engine
from pyramids.feature import FeatureCollection, create_points, create_polygon

if TYPE_CHECKING:
    from pyramids.dataset.dataset import (  # noqa: F401  (forward ref in _Engine["Dataset"])
        Dataset,
    )


# A degenerate geotransform -- a zero cell size, or a rotation that collapses
# the parallelogram -- describes cells with no extent. Answering 0.0 would make
# `domain_area` report no ground for a raster full of data.
_NO_EXTENT = (
    "the raster's geotransform gives its cells no area; check the cell size "
    "and rotation terms"
)


class _Cell(_Engine["Dataset"]):
    """Cell-geometry operations on a Dataset.

    Owns the real implementations of `get_cell_coords`, the private cell-geometry
    cores `_cell_polygons` / `_cell_points` (public entry point:
    `Dataset.to_geodataframe`), and the coordinate conversions `rowcol`
    (map coordinates or a point table -> array indices) and `xy` (its inverse).
    `nearest_cell` and `map_to_array_coordinates` are deprecated aliases of
    `rowcol(points, clip=True)`, removed in 0.90.0. `Dataset` exposes a same-named
    facade for the public methods, so `ds.get_cell_coords(...)` and
    `ds.cell.get_cell_coords(...)` are equivalent.
    """

    def xy(
        self,
        rows: np.typing.ArrayLike,
        cols: np.typing.ArrayLike,
        *,
        center: bool = True,
    ) -> tuple[Any, Any]:
        """Map array indices ``(row, col)`` to map coordinates ``(x, y)``.

        See :meth:`Dataset.xy` for the full contract (scalar in, scalar out; sequence in,
        two lists out).
        """
        # np.ndim == 0 treats Python scalars, NumPy scalars, and 0-d arrays alike.
        scalar = np.ndim(rows) == 0 and np.ndim(cols) == 0
        xs_arr, ys_arr = self._ds.transform.apply(cols, rows, center=center)
        xs = [float(value) for value in xs_arr]
        ys = [float(value) for value in ys_arr]
        return (xs[0], ys[0]) if scalar else (xs, ys)

    def rowcol(
        self,
        x: np.typing.ArrayLike | FeatureCollection | GeoDataFrame | DataFrame,
        y: np.typing.ArrayLike | None = None,
        *,
        clip: bool = False,
    ) -> tuple[Any, Any] | np.typing.NDArray:
        """Map map coordinates to array indices ``(row, col)``.

        The one world-to-array-index method (#1693). It takes either coordinates or a
        table of points, and the container it returns follows the input:

        - scalars -> ``(row, col)`` ints;
        - sequences -> ``([rows], [cols])`` lists of ints, symmetric with :meth:`xy`;
        - a point table (`FeatureCollection` / `GeoDataFrame` / `DataFrame` with ``x``
          and ``y`` columns), passed alone -> an ``(N, 2)`` array of ``[row, col]``.

        Computed from the exact inverse affine :attr:`transform`, so non-square pixels
        and rotated grids are handled, and a coordinate lying exactly on a cell boundary
        belongs to the cell that contains it under the half-open convention -- the
        upper/right one.

        That boundary rule holds to the floating-point accuracy of the coordinates. On a
        rotated grid a cell corner is not exactly representable, so a coordinate produced
        by the forward transform (for example by `get_cell_coords(location="corner")`)
        carries a rounding residue, and flooring at an exact boundary turns that residue
        into a one-cell difference -- occasionally an out-of-range index for a point on
        the outer edge. The inversion itself is exact to within a bit
        (:meth:`GeoTransform.invert` solves the 2x2 system), so this is irreducible at the
        boundary rather than something a more careful inverse would fix. Interior
        coordinates are unaffected.

        Coordinates are taken as already being in the raster's own CRS. A point table
        carrying its own CRS is **not** reprojected -- a mismatched one silently yields
        the wrong indices -- so reproject it first, or use
        :meth:`Analysis.sample` with `points_crs=`, which does it for you.

        Args:
            x: X (longitude/easting) coordinate(s), or a point table passed on its own.
            y: Y (latitude/northing) coordinate(s). Omit when `x` is a point table.
            clip: When `True`, clamp the result onto the grid, so a point outside the
                raster reports its nearest edge cell. Default `False`, which reports
                the honest index -- negative, or `>=` the row/column count -- for a
                point that no cell contains.

        Returns:
            tuple | np.ndarray: ``(row, col)`` ints for scalar input,
                ``([rows], [cols])`` lists for sequence input, or an ``(N, 2)`` index
                array for a point table.

        Raises:
            TypeError: A point table was passed together with `y`, or a single argument
                was given that is neither a point table nor one half of a coordinate
                pair.
            ValueError: The table carries non-point geometry, or it is a `DataFrame`
                without `x` and `y` columns.

        Examples:
            - A `DataFrame` with `x`/`y` columns, passed on its own:

              ```python
              >>> import numpy as np
              >>> import pandas as pd
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.randint(1, 3, size=(2, 10, 10))
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> points = pd.DataFrame({"x": [0.025, 0.175, 0.375], "y": [0.025, 0.225, 0.125]})
              >>> print(dataset.cell.rowcol(points, clip=True))
              [[0 0]
               [0 3]
               [0 7]]

              ```

            - A `GeoDataFrame` with POINT geometry works the same way:

              ```python
              >>> from shapely.geometry import Point
              >>> from geopandas import GeoDataFrame
              >>> gdf = GeoDataFrame(
              ...     {"geometry": [Point(0.025, 0.025), Point(0.175, 0.225), Point(0.375, 0.125)]}
              ... )
              >>> print(dataset.cell.rowcol(gdf, clip=True))
              [[0 0]
               [0 3]
               [0 7]]

              ```
        """
        result: tuple[Any, Any] | np.typing.NDArray
        if isinstance(x, (FeatureCollection, GeoDataFrame, DataFrame)):
            if y is not None:
                raise TypeError(
                    "rowcol: a point table is the only positional argument; drop `y`, "
                    "which is for coordinate input."
                )
            # A non-point geometry reaches `_points_to_xy` as a vertex sequence and dies
            # with a bare "setting an array element with a sequence" -- the same cryptic
            # failure `extract` grew a guard against. `rowcol` is the canonical table
            # entry point now, so it owns the guard too (#1693).
            geometry_types = set(getattr(x, "geom_type", []))
            if geometry_types - {"Point"}:
                raise ValueError(
                    "rowcol expects Point geometries - one cell is looked up per point; "
                    f"given {sorted(geometry_types)}. Convert to points first (for "
                    "example with `FeatureCollection.centroid`)."
                )
            # Reuses the one points->xy parser, which also owns the error messages for
            # an unsupported type and for a DataFrame without x/y columns.
            xy = self._ds.analysis._points_to_xy(x)
            rows_idx, cols_idx = self._rowcol_indices(xy[:, 0], xy[:, 1], clip=clip)
            result = np.column_stack([rows_idx, cols_idx]).astype(int, copy=False)
        elif y is None:
            raise TypeError(
                "rowcol: pass both `x` and `y` for coordinate input, or a point table "
                "(FeatureCollection, GeoDataFrame, or DataFrame with x/y columns) on "
                f"its own; got a single {type(x)} argument."
            )
        else:
            # np.ndim == 0 treats Python scalars, NumPy scalars, and 0-d arrays alike.
            scalar = np.ndim(x) == 0 and np.ndim(y) == 0
            rows_idx, cols_idx = self._rowcol_indices(x, y, clip=clip)
            if scalar:
                result = (int(rows_idx[0]), int(cols_idx[0]))
            else:
                # Python lists for sequence input, matching xy() so the two companions
                # have a symmetric container contract.
                result = (
                    [int(value) for value in rows_idx],
                    [int(value) for value in cols_idx],
                )
        return result

    def _rowcol_indices(
        self, x: np.typing.ArrayLike, y: np.typing.ArrayLike, *, clip: bool
    ) -> tuple[np.typing.NDArray, np.typing.NDArray]:
        """The shared index computation behind every :meth:`rowcol` input form.

        Inverts the exact affine and floors, so a coordinate on a cell boundary falls in
        the cell that contains it; `clip` then clamps the result onto the grid.

        Args:
            x: X coordinate(s).
            y: Y coordinate(s).
            clip: Clamp the indices onto the grid.

        Returns:
            tuple: The integer ``(rows, cols)`` index arrays.
        """
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        y_arr = np.atleast_1d(np.asarray(y, dtype=float))
        cols_f, rows_f = self._ds.transform.invert(x_arr, y_arr)
        rows_idx = np.floor(rows_f).astype(int)
        cols_idx = np.floor(cols_f).astype(int)
        if clip:
            rows_idx = np.clip(rows_idx, 0, self._ds.rows - 1)
            cols_idx = np.clip(cols_idx, 0, self._ds.columns - 1)
        return rows_idx, cols_idx

    def get_cell_coords(
        self, location: str = "center", domain_only: bool = False
    ) -> np.typing.NDArray:
        """Get coordinates for the center/corner of cells inside the dataset domain.

        Returns the coordinates of the cell centers inside the domain (only the cells that
        do not have nodata value)

        Args:
            location (str):
                Location of the coordinates. Use `center` for the center of a cell, `corner` for the corner of the
                cell (top-left corner).
            domain_only (bool):
                True to exclude the cells out of the domain. Default is False. The domain is judged
                against band 0's stored values, where `no_data_value` lives, so a CF-packed band's
                gaps are excluded too.

        Returns:
            np.ndarray:
                `(N, 2)` array of `(x, y)` coordinates in row-major cell order: every cell, or only the
                domain cells when `domain_only=True`.

        Raises:
            ValueError: `location` is neither `center` nor `corner`.

        Examples:
            - Create `Dataset` consists of 1 bands, 3 rows, 3 columns, at the point lon/lat (0, 0).

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.randint(1,3, size=(3, 3))
              >>> top_left_corner = (0, 0)
              >>> cell_size = 0.05
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
              ... )

              ```

            - Get the coordinates of the center of cells inside the domain.

              ```python
              >>> coords = dataset.cell.get_cell_coords()
              >>> print(coords)
              [[ 0.025 -0.025]
               [ 0.075 -0.025]
               [ 0.125 -0.025]
               [ 0.025 -0.075]
               [ 0.075 -0.075]
               [ 0.125 -0.075]
               [ 0.025 -0.125]
               [ 0.075 -0.125]
               [ 0.125 -0.125]]

              ```

            - Get the coordinates of the top left corner of cells inside the domain.

              ```python
              >>> coords = dataset.cell.get_cell_coords(location="corner")
              >>> print(coords)
              [[ 0.    0.  ]
               [ 0.05  0.  ]
               [ 0.1   0.  ]
               [ 0.   -0.05]
               [ 0.05 -0.05]
               [ 0.1  -0.05]
               [ 0.   -0.1 ]
               [ 0.05 -0.1 ]
               [ 0.1  -0.1 ]]

              ```
        """
        location = location.lower()
        if location not in ["center", "corner"]:
            raise ValueError(
                "The location parameter can have one of these values: 'center', 'corner', "
                f"but the value: {location} is given."
            )

        if location == "center":
            add_value = 0.5
        else:
            add_value = 0
        _, cell_size_x, _, _, _, cell_size_y = self._ds.geotransform

        if cell_size_x != cell_size_y:
            if np.abs(cell_size_x) != np.abs(cell_size_y):
                self._ds.logger.warning(
                    f"The given raster does not have a square cells, the cell size is "
                    f"{cell_size_x}*{cell_size_y} "
                )

        no_val = (
            self._ds.no_data_value[0]
            if self._ds.no_data_value[0] is not None
            else np.nan
        )
        # Stored counts: only *which* cells are in the domain matters here, and that
        # is decided against the stored sentinel. A physical read of a packed band
        # never contains it, so every gap came back as a cell.
        arr = self._ds.io.read_array(band=0, unpack=False)
        if domain_only and no_val not in arr:
            self._ds.logger.warning(
                "The no data value does not exist in the band, so all the cells will be considered, and the "
                "domain_only filter will not be applied."
            )

        mask_values: list[Any] | None = [no_val] if domain_only else None
        indices = get_indices2(arr, mask=mask_values)

        rows = np.asarray([i[0] for i in indices], dtype=float) + add_value
        cols = np.asarray([i[1] for i in indices], dtype=float) + add_value
        # Delegate the pixel->map affine to the GeoTransform primitive, which already applies
        # the full affine including the rotation/skew terms (geotransform [2]/[4]) -- dropping
        # them would silently mislocate a rotated raster's cells. `cols`/`rows` already carry
        # the center/corner half-cell shift via `add_value`, so no extra `center=` offset here.
        x, y = self._ds.transform.apply(cols, rows)
        coords = np.column_stack((x, y))

        return coords

    def _attach_crs(self, gdf: GeoDataFrame) -> None:
        """Label `gdf` in place with the raster's CRS, or leave it unprojected.

        Uses the resolved CRS *spec* (the EPSG code when it is resolvable downstream,
        else the WKT), routed through `crs_from_user_input` rather than a bare `epsg=`:
        geopandas resolves a code with pyproj, which cannot look up a code only GDAL's
        PROJ database carries (issue #943). Passing the bare `_get_epsg()` code alone was
        `None` for a valid CRS with no EPSG authority (a custom projection or a proj4/WKT
        reprojection), which crashed `set_crs` and, before #893, silently mislabelled such
        cells as EPSG:4326 (issue #979). `crs_spec` is `None` only when the raster truly
        has no CRS -- then the frame is left unprojected.

        Args:
            gdf (GeoDataFrame): The frame to label in place.
        """
        crs = crs_spec(self._ds.epsg, self._ds.crs)
        if crs is not None:
            gdf.set_crs(crs_from_user_input(crs), inplace=True)

    def cell_area(self, unit: str = "m2") -> np.ndarray:
        """The ground area each cell covers, honouring the raster's own CRS.

        `cell_size` answers in the CRS's units, which for a geographic raster
        are degrees -- and a degree of longitude is 111 km at the equator and
        19 km at 80 degrees north. Anything asking "how much ground is this"
        therefore cannot use it, and `to_geodataframe(geometry="polygon",
        values=False).area` does not help either: those polygons are in the same
        degrees, so every cell on the
        grid reports the identical area.

        Two cases, decided by the CRS:

        * **projected** -- the cell is a parallelogram in a linear unit, so its
          area is the absolute determinant of the geotransform's linear part,
          `|dx*dy - rx*ry|`, converted from the CRS's own linear unit. Constant
          across the raster, rotation included.
        * **geographic** -- the area is integrated in closed form over the
          CRS's own ellipsoid, not taken on a sphere of an assumed radius and
          not approximated by a geodesic polygon. A cell is bounded by
          parallels, which are not geodesics, so a geodesic routine bows its
          north and south edges poleward and biases every partial domain. Every
          cell in a row shares a latitude band and therefore an area, so the
          whole raster costs one vectorised pass over the row edges.

        Args:
            unit: `m2` (default), `km2` or `ha`. Case and surrounding
                whitespace are ignored, so `KM2` and `" km2 "` also work.

        Returns:
            np.ndarray: Area per cell, shaped like the band, and always a
            **read-only broadcast view** -- over one value per row for a
            geographic raster, over a single value for a projected one, rotated
            or not. Reading and arithmetic behave as usual (`values * areas`);
            assigning into it raises, so call `.copy()` for a writeable array.

            The view is what keeps a global 1-degree grid at 180 stored floats
            rather than 64 800, but only while it stays a view: `nbytes`
            reports the expanded size, and pickling, `np.save` and `reshape`
            all materialise the full array. `domain_area` sums it without
            doing so.

        Raises:
            CRSError: The raster carries neither an EPSG code nor a WKT, so
                nothing says what its coordinates measure. A `ValueError`
                subclass, so an `except ValueError` still catches it.
            ValueError: `unit` is not recognised, or the raster is geographic
                *and* rotated -- a case where cells in one row no longer share
                a latitude band, and which is better solved by warping to a
                north-up grid or a projected CRS than by spending a geodesic
                call on every cell. Also when the CRS is neither geographic nor
                projected, so its axes are not a ground plane -- a geocentric
                or engineering CRS, since pyproj reads `is_geographic` and
                `is_projected` through a compound CRS to its horizontal part;
                when a geographic CRS names no ellipsoid to integrate over, or
                names a prolate one; when a row lies entirely beyond a pole;
                and when the geotransform leaves the cells no extent -- a zero
                cell size, or a rotation that collapses the parallelogram.

        Examples:
            - A projected raster has one area for every cell, straight from the
              geotransform:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> geo_ref = GeoReference(top_left_corner=(0.0, 0.0), cell_size=30.0, epsg=32636)
                >>> raster = Dataset.from_array(np.ones((2, 2), "float32"), geo_ref=geo_ref)
                >>> raster.cell.cell_area().tolist()
                [[900.0, 900.0], [900.0, 900.0]]

                ```
            - A geographic raster's cells shrink towards the pole, which is the
              whole reason this method exists:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> geo_ref = GeoReference(top_left_corner=(0.0, 90.0), cell_size=1.0, epsg=4326)
                >>> raster = Dataset.from_array(np.ones((90, 4), "float32"), geo_ref=geo_ref)
                >>> areas = raster.cell.cell_area(unit="km2")
                >>> round(float(areas[89, 0]))     # the row touching the equator
                12308
                >>> round(float(areas[0, 0]))      # the row touching the pole
                109

                ```
            - Rotation is refused rather than answered approximately, because a
              row's cells no longer share a latitude band:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> geo_ref = GeoReference(geo=(0.0, 1.0, 0.2, 90.0, 0.2, -1.0), epsg=4326)
                >>> raster = Dataset.from_array(np.ones((4, 4), "float32"), geo_ref=geo_ref)
                >>> raster.cell.cell_area()  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: a rotated geographic raster ... warp it to a north-up grid ...

                ```

        See Also:
            Analysis.domain_area: The area-weighted sibling of
                `count_domain_cells`, which sums this over a band's valid cells
                without materialising it.
        """
        scale = _area_scale(unit)
        geo = self._ds.geotransform
        # The same route `_attach_crs` takes, for the same reasons: the EPSG
        # code when it resolves and the WKT otherwise (#943), with `None`
        # meaning the raster truly has no CRS rather than an empty string
        # that every downstream constructor rejects opaquely (#979). Resolving
        # from `self._ds.crs` alone would let one raster answer through
        # `_cell_polygons` and fail here. `require_crs_spec` raises the
        # project's `CRSError`, itself a `ValueError`, naming the fix.
        crs = crs_from_user_input(
            require_crs_spec(self._ds.epsg, self._ds.crs, "compute cell area")
        )
        if crs.is_geographic:
            if bool(geo[2]) or bool(geo[4]):
                raise ValueError(
                    "a rotated geographic raster has cells that do not share a "
                    "latitude band, so its area cannot be resolved per row; "
                    "warp it to a north-up grid or to a projected CRS first"
                )
            per_row = self._parallel_row_areas(crs) / scale
            # Checked before the broadcast, not after. `per_row > 0.0` on the
            # expanded view would allocate one byte per pixel -- 400 MB on a
            # 20000x20000 raster, and a `MemoryError` on the out-of-core grids
            # this method exists to serve -- to test `rows` distinct numbers.
            if not np.all(per_row > 0.0):
                raise ValueError(_NO_EXTENT)
            areas = np.broadcast_to(
                per_row[:, np.newaxis], (self._ds.rows, self._ds.columns)
            )
        elif crs.is_projected:
            # `unit_conversion_factor` is metres per CRS unit, so it squares.
            metres = crs.axis_info[0].unit_conversion_factor
            determinant = abs(geo[1] * geo[5] - geo[2] * geo[4])
            one = determinant * metres * metres / scale
            if one <= 0.0:
                raise ValueError(_NO_EXTENT)
            areas = np.broadcast_to(np.float64(one), (self._ds.rows, self._ds.columns))
        else:
            # Geocentric and engineering CRSs reach here. Their axes are not a
            # ground plane, so a determinant of the geotransform is not an area
            # of anything -- better to say so than to return a number that
            # looks like one. A compound CRS does not reach here: pyproj reads
            # `is_geographic` / `is_projected` through to its horizontal part,
            # so a DEM with a vertical datum takes the branch it should.
            raise ValueError(
                f"the raster's CRS is neither geographic nor projected "
                f"({crs.type_name}), so its cells have no ground area; "
                "reproject it to a projected or geographic CRS first"
            )
        return areas

    def _parallel_row_areas(self, crs: CRS) -> np.ndarray:
        """Square metres of one cell in each row, on the CRS's own ellipsoid.

        A raster cell is bounded by two **parallels** and two meridians, and a
        parallel is not a geodesic anywhere but the equator. Asking a geodesic
        polygon routine for the area therefore bows each north and south edge
        poleward, and the residual does not cancel within the cell: it biases
        every partial domain, by 2.6e-05 per cell at 1 degree and 3.7e-02 at
        30. It hides in a global total, where the bulges of vertically adjacent
        rows telescope away exactly, which is why an ungapped-globe check
        cannot see it at any cell size.

        So the area is integrated in closed form instead: `_zone_areas` gives
        the ellipsoidal area between each pair of parallels, and the answer is
        that times the longitude span. Vectorised over rows, exact at any cell
        size, and it needs no geodesic call at all.

        Args:
            crs: The raster's CRS, already resolved.

        Returns:
            np.ndarray: One area per row, in square metres, in row order.

        Raises:
            ValueError: The CRS's datum names no ellipsoid, so there is no
                figure of the earth to integrate over, or a row of the raster
                lies entirely beyond a pole. `_zone_areas` adds one more
                refusal this propagates: a prolate ellipsoid.
        """
        geod = crs.get_geod()
        if geod is None:
            # A geographic CRS whose datum names no ellipsoid: there is no
            # figure of the earth to integrate over, so there is no area.
            raise ValueError(
                "the raster's geographic CRS declares no ellipsoid, so its "
                "cells have no ground area; reproject it to one that does"
            )
        _, dx, _, top, _, dy = self._ds.geotransform
        # The geotransform speaks the CRS's angular unit, which is degrees for
        # every ordinary geographic CRS but grads for a few (EPSG:4807). The
        # factor converts to radians, so the latitudes have to travel through
        # it too rather than being handed to `deg2rad`.
        to_radians = crs.axis_info[0].unit_conversion_factor
        edges = (top + np.arange(self._ds.rows + 1) * dy) * to_radians
        span = abs(dx) * to_radians
        pole = np.pi / 2
        # A single edge past the pole is ordinary and handled by the clip in
        # `_zone_areas`: a cell-centred global grid (ERA5's, say) puts its
        # first edge half a cell beyond 90, and the half of that cell which
        # exists is exactly what the clipped integral returns. A row with
        # *both* edges outside is a different thing -- it describes ground that
        # is not on the ellipsoid at all, and clipping would silently hand it
        # back as a zero-area row for the caller to sum.
        above = (edges[:-1] > pole) & (edges[1:] > pole)
        below = (edges[:-1] < -pole) & (edges[1:] < -pole)
        off = above | below
        if off.any():
            degrees = np.degrees(edges)
            raise ValueError(
                f"the raster's latitude extent runs off the ellipsoid: it "
                f"spans {degrees[0]:.6g} to {degrees[-1]:.6g} degrees, so "
                f"{int(off.sum())} of its {self._ds.rows} rows lie entirely "
                "beyond a pole; crop or re-georeference it first"
            )
        return self._zone_areas(edges, geod.a, geod.f) * span

    @staticmethod
    def _zone_areas(edges: np.ndarray, a: float, f: float) -> np.ndarray:
        """Area between consecutive parallels, per radian of longitude.

        The ellipsoidal area element is
        `a^2 (1 - e^2) cos(phi) / (1 - e^2 sin^2 phi)^2`. Its antiderivative in
        latitude is

            `a^2 (1 - e^2) [ sin/(2(1 - e^2 sin^2)) + arctanh(e sin)/(2e) ]`,

        so a band's area is that evaluated at two parallels and subtracted.
        Subtracting it *as written* is the problem: the antiderivative is
        4.1e13 at the pole while the band against it at 1e-6 degrees covers
        6.2e-03 m2 per radian of longitude, and the difference of two nearly
        equal doubles keeps none of that. It reaches exactly `0.0` near the
        pole at 1e-7 degrees, which then trips the no-extent guard and refuses
        the raster.

        So the subtraction is done first, in closed form, and never evaluated:

        * `sin(u) - sin(l) = 2 cos((u+l)/2) sin((u-l)/2)`, exact for any gap;
        * the rational term differences to
          `(sin u - sin l)(1 + e^2 sin u sin l) / (2 (1 - e^2 sin^2 u)(1 - e^2 sin^2 l))`;
        * `arctanh x - arctanh y = arctanh((x - y)/(1 - xy))`.

        Every one carries the small quantity through as a factor, so the answer
        keeps full relative precision at any cell size.

        Args:
            edges: Row edge latitudes in **radians**, `rows + 1` of them.
            a: The ellipsoid's semi-major axis, in metres.
            f: Its flattening; `0.0` for a sphere.

        Returns:
            np.ndarray: One area per row, in square metres per radian of
            longitude, in row order and never negative -- `0.0` when a band's
            two edges coincide, which the caller refuses as a cell with no
            extent.

        Raises:
            ValueError: `f` is negative, describing a prolate figure that this
                closed form does not cover.
        """
        # Clipped before the sine, because past the pole the sine turns back
        # down and the integral would answer for the wrong latitude: an edge at
        # 100 degrees reads as 80 and yields a plausible 2.06e9 m2 for ground
        # that does not exist. Nothing here can produce a `nan` -- `|e sin| < 1`
        # always, so `arctanh` stays finite -- the hazard is a wrong number, not
        # an obvious one. `_parallel_row_areas` refuses a row that is entirely
        # outside; this keeps the routine honest for the half-cell that is not.
        latitude = np.clip(edges, -np.pi / 2, np.pi / 2)
        upper, lower = latitude[:-1], latitude[1:]
        sine_difference = (
            2.0 * np.cos((upper + lower) / 2.0) * np.sin((upper - lower) / 2.0)
        )
        eccentricity_squared = f * (2.0 - f)
        if f < 0.0:
            # Guarded separately from the sphere: a prolate figure gives a
            # negative `e^2`, whose `arctanh` form turns into an `arctan` one.
            # No geodetic datum is prolate, so refusing beats quietly handing
            # back the spherical answer, which is what `e^2 <= 0` used to do.
            raise ValueError(
                f"the CRS's ellipsoid is prolate (flattening {f}), which cell "
                "area is not derived for; reproject to an oblate or spherical "
                "datum first"
            )
        if eccentricity_squared <= 0.0:
            # A spherical datum -- every major weather model ships GRIB on one.
            # `<=` rather than `==` because a prolate figure, the only way this
            # goes negative, is already refused above: reaching here with a
            # non-positive `e^2` means it is exactly zero.
            # Both terms above tend to `(sin u - sin l)/2` as `e` vanishes, so
            # the general form's division by `e` is avoided rather than
            # approached.
            areas = a * a * sine_difference
        else:
            sine_upper, sine_lower = np.sin(upper), np.sin(lower)
            eccentricity = np.sqrt(eccentricity_squared)
            product = eccentricity_squared * sine_upper * sine_lower
            rational = (
                sine_difference
                * (1.0 + product)
                / (
                    2.0
                    * (1.0 - eccentricity_squared * sine_upper * sine_upper)
                    * (1.0 - eccentricity_squared * sine_lower * sine_lower)
                )
            )
            inverse = np.arctanh(eccentricity * sine_difference / (1.0 - product)) / (
                2.0 * eccentricity
            )
            areas = a * a * (1.0 - eccentricity_squared) * (rational + inverse)
        return np.asarray(np.abs(areas), dtype="float64")

    def _cell_polygons(self, domain_only: bool = False) -> GeoDataFrame:
        """Get a polygon shapely geometry for the raster cells.

        Private core behind :meth:`Dataset.to_geodataframe` (``geometry="polygon",
        values=False``). Returns a ``GeoDataFrame`` with ``geometry`` + ``id`` columns.

        Args:
            domain_only (bool):
                True to get the polygons of the cells inside the domain.

        Returns:
            GeoDataFrame:
                With two columns, geometry, and id. The frame is labelled with the
                raster's own CRS -- its EPSG code when that code is resolvable
                downstream, otherwise its WKT (so a custom authority-less projection, or
                a code only GDAL's PROJ database carries, is preserved rather than
                fabricated as EPSG:4326) -- or left unprojected (`crs=None`) when the
                raster has no CRS.

        Examples:
            - Create `Dataset` consists of 1 band, 3 rows, 3 columns, at the point lon/lat (0, 0).

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.randint(1,3, size=(3, 3))
              >>> top_left_corner = (0, 0)
              >>> cell_size = 0.05
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
              ... )

              ```

            - Get the coordinates of the center of cells inside the domain.

              ```python
              >>> gdf = dataset.cell._cell_polygons()
              >>> print(gdf)  # doctest: +NORMALIZE_WHITESPACE
                                                     geometry  id
              0  POLYGON ((0 0, 0.05 0, 0.05 -0.05, 0 -0.05, 0 0))   0
              1  POLYGON ((0.05 0, 0.1 0, 0.1 -0.05, 0.05 -0.05...   1
              2  POLYGON ((0.1 0, 0.15 0, 0.15 -0.05, 0.1 -0.05...   2
              3  POLYGON ((0 -0.05, 0.05 -0.05, 0.05 -0.1, 0 -0...   3
              4  POLYGON ((0.05 -0.05, 0.1 -0.05, 0.1 -0.1, 0.0...   4
              5  POLYGON ((0.1 -0.05, 0.15 -0.05, 0.15 -0.1, 0....   5
              6  POLYGON ((0 -0.1, 0.05 -0.1, 0.05 -0.15, 0 -0....   6
              7  POLYGON ((0.05 -0.1, 0.1 -0.1, 0.1 -0.15, 0.05...   7
              8  POLYGON ((0.1 -0.1, 0.15 -0.1, 0.15 -0.15, 0.1...   8
              >>> fig, ax = dataset.plot()  # doctest: +SKIP
              >>> gdf.plot(ax=ax, facecolor='none', edgecolor="gray", linewidth=2)  # doctest: +SKIP
              <Axes: >

              ```

        ![get_cell_polygons](./../../_images/dataset/get_cell_polygons.png)
        """
        coords = self.get_cell_coords(location="corner", domain_only=domain_only)
        # Step one column and one row through the affine rather than offsetting both
        # axes by the pixel *width*. Using geotransform[1] for x and y made every
        # cell square: on a raster with 2 x 5 pixels the polygons came back 2 x 2.
        # Expressed as vector steps it also carries the rotation terms, so a skewed
        # raster yields the right parallelogram instead of an axis-aligned box.
        _, col_dx, row_dx, _, col_dy, row_dy = self._ds.geotransform
        x = np.zeros((coords.shape[0], 4))
        y = np.zeros((coords.shape[0], 4))
        x[:, 0] = coords[:, 0]
        y[:, 0] = coords[:, 1]
        x[:, 1] = x[:, 0] + col_dx
        y[:, 1] = y[:, 0] + col_dy
        x[:, 2] = x[:, 0] + col_dx + row_dx
        y[:, 2] = y[:, 0] + col_dy + row_dy
        x[:, 3] = x[:, 0] + row_dx
        y[:, 3] = y[:, 0] + row_dy

        # Stack once into (n_cells, 4, 2) and hand each cell's ring straight to
        # the polygon builder. The previous form transposed the corners through
        # four intermediate lists of tuples and then re-indexed them per cell,
        # allocating 4 * n_cells tuples before a single polygon was built.
        rings = np.stack((x, y), axis=-1)
        polygons = [create_polygon(ring) for ring in rings.tolist()]
        gdf = gpd.GeoDataFrame(geometry=polygons)
        self._attach_crs(gdf)
        gdf["id"] = gdf.index
        return gdf

    def _cell_points(
        self, location: str = "center", domain_only: bool = False
    ) -> GeoDataFrame:
        """Get a point shapely geometry for the raster cells center point.

        Private core behind :meth:`Dataset.to_geodataframe` (``geometry="point",
        values=False``). Returns a ``GeoDataFrame`` with ``geometry`` + ``id`` columns.

        Args:
            location (str):
                Location of the point, ["corner", "center"]. Default is "center".
            domain_only (bool):
                True to get the points of the cells inside the domain only.

        Returns:
            GeoDataFrame:
                With two columns, geometry, and id. The frame is labelled with the
                raster's own CRS -- its EPSG code when that code is resolvable
                downstream, otherwise its WKT (so a custom authority-less projection, or
                a code only GDAL's PROJ database carries, is preserved rather than
                fabricated as EPSG:4326) -- or left unprojected (`crs=None`) when the
                raster has no CRS.

        Examples:
            - Create `Dataset` consists of 1 band, 3 rows, 3 columns, at the point lon/lat (0, 0).

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.randint(1,3, size=(3, 3))
              >>> top_left_corner = (0, 0)
              >>> cell_size = 0.05
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
              ... )

              ```

            - Get the coordinates of the center of cells inside the domain.

              ```python
              >>> gdf = dataset.cell._cell_points()
              >>> print(gdf)
                             geometry  id
              0  POINT (0.025 -0.025)   0
              1  POINT (0.075 -0.025)   1
              2  POINT (0.125 -0.025)   2
              3  POINT (0.025 -0.075)   3
              4  POINT (0.075 -0.075)   4
              5  POINT (0.125 -0.075)   5
              6  POINT (0.025 -0.125)   6
              7  POINT (0.075 -0.125)   7
              8  POINT (0.125 -0.125)   8
              >>> fig, ax = dataset.plot()  # doctest: +SKIP
              >>> gdf.plot(ax=ax, facecolor='black', linewidth=2)  # doctest: +SKIP
              <Axes: >

              ```

            ![get_cell_points](./../../_images/dataset/get_cell_points.png)

            - Get the coordinates of the top left corner of cells inside the domain.

              ```python
              >>> gdf = dataset.cell._cell_points(location="corner")
              >>> print(gdf)  # doctest: +NORMALIZE_WHITESPACE
                          geometry  id
              0         POINT (0 0)   0
              1      POINT (0.05 0)   1
              2       POINT (0.1 0)   2
              3     POINT (0 -0.05)   3
              4  POINT (0.05 -0.05)   4
              5   POINT (0.1 -0.05)   5
              6      POINT (0 -0.1)   6
              7   POINT (0.05 -0.1)   7
              8    POINT (0.1 -0.1)   8
              >>> fig, ax = dataset.plot()  # doctest: +SKIP
              >>> gdf.plot(ax=ax, facecolor='black', linewidth=4)  # doctest: +SKIP
              <Axes: >

              ```

            ![get_cell_points-corner](./../../_images/dataset/get_cell_points-corner.png)
        """
        coords = self.get_cell_coords(location=location, domain_only=domain_only)
        coords_tuples = list(zip(coords[:, 0], coords[:, 1]))
        points = create_points(coords_tuples)
        gdf = gpd.GeoDataFrame(geometry=points)
        self._attach_crs(gdf)
        gdf["id"] = gdf.index
        return gdf

    def map_to_array_coordinates(self, points):
        """Deprecated alias for :meth:`rowcol`.

        Renamed to `nearest_cell` once, and now folded into `rowcol`, which answers the
        same question for every input form. Removed in 0.90.0.
        """
        warnings.warn(
            "`map_to_array_coordinates` is deprecated and will be removed in 0.90.0; "
            "use `rowcol(points, clip=True)`.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.rowcol(points, clip=True)

    def nearest_cell(
        self,
        points: GeoDataFrame | FeatureCollection | DataFrame,
    ) -> np.typing.NDArray:
        """Deprecated alias for :meth:`rowcol`.

        `rowcol` now takes a point table directly and returns the same `(N, 2)` index
        array, so this method is a strict subset of it. Folding it in also fixed two
        defects it had: a coordinate lying exactly on a cell boundary landed in the
        neighbouring cell, and a rotated grid was mis-indexed, because the per-axis
        coordinate search cannot represent a sheared lattice (#1693).

        Removed in 0.90.0 -- use `rowcol(points, clip=True)`, where `clip=True` keeps
        this method's behaviour of reporting the nearest edge cell for a point that
        falls outside the grid.

        Args:
            points: A point `FeatureCollection` / `GeoDataFrame`, or a `DataFrame`
                carrying `x` and `y` columns.

        Returns:
            np.ndarray: An `(N, 2)` array of `[row, col]` indices.
        """
        warnings.warn(
            "`nearest_cell` is deprecated and will be removed in 0.90.0; use "
            "`rowcol(points, clip=True)` -- one method for coordinates and point "
            "tables alike.",
            DeprecationWarning,
            stacklevel=2,
        )
        # The table branch of `rowcol` always returns the (N, 2) array; narrow the
        # method's declared union for this alias's own annotation.
        return cast("np.typing.NDArray", self.rowcol(points, clip=True))
