"""Vectorize engine.

Owns the Vectorize family of operations on a Dataset. Accessed as
``ds.vector``; the same-named facades on ``Dataset`` were removed at 0.90.0 (#1645), so the
engine is now the only spelling.
"""

from __future__ import annotations

import collections
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
from geopandas.geodataframe import GeoDataFrame
from osgeo import gdal, ogr
from pyproj import CRS
from shapely.geometry import LineString

from pyramids.base._band_layout import (
    normalize_band_selection,
)
from pyramids.base._domain import is_no_data, is_stored_no_data
from pyramids.base._dtypes import (
    gdal_to_ogr_dtype,
)
from pyramids.base.crs import (
    crs_equal,
    reproject_coordinates,
    require_crs_spec,
    sr_from_wkt,
)
from pyramids.feature import FeatureCollection
from pyramids.feature import _ogr as _feature_ogr

if TYPE_CHECKING:
    from pyramids.dataset.dataset import Dataset

from pyramids.dataset._driver import (
    MEMORY_DRIVER,
    copy_yields_writable,
    resolve_output_driver,
)
from pyramids.dataset.engines._base import _Engine, logger
from pyramids.dataset.engines._validate import validate_band_index
from pyramids.dataset.transform import GeoTransform
from pyramids.dataset.window import Window

# Search order for the nearest valid neighbour: the four orthogonals first
# (right, left, bottom, top), then the diagonals. Matches the order the original
# if/elif chain tried them, so a cell that was filled before is filled from the
# same direction now.
_NEIGHBOUR_OFFSETS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (-1, -1),
    (1, -1),
    (1, 1),
)


# Scratch column carrying each cell's index in the full raster, so tiles read
# out of order can be restored to row-major before the frame is returned.
_CELL_ORDER = "_pyramids_cell_order"

# When `to_geodataframe(tile=None)` auto-selects, read the whole array only if
# it is at most this many bytes; a larger raster is read tile by tile so the full-band
# ndarray is never allocated (#969) -- the resulting DataFrame still scales with the
# surviving non-no-data cells. 256 MiB keeps the fast whole-array path for everyday
# rasters while bounding the pathological case.
_AUTO_TILE_BYTES = 256 * 1024 * 1024

# Ceiling on how many steps one `trace_streamlines` call may integrate. The default step
# is half a cell divided by the field's fastest cell, so a single QC spike -- or any
# outlier -- sets the step for every parcel: a 50x50 field of 1 m/s with one 500 m/s cell
# asked for 49,000 steps over a day, for parcels that never move faster than 1 m/s. This
# bounds that the way `_AUTO_TILE_BYTES` above bounds `to_geodataframe`'s whole-array
# read. Measured at the ceiling: one path is 20,001 vertices x 2 coords x 8 B = 313 KB,
# and the position history for the default 200 seeds is 61 MB, which `np.stack` then
# copies once more before the geometries are built. That is the per-call peak the figure
# is chosen against.
_MAX_STEPS = 20_000


def _sample_bilinear(
    fields: tuple[np.ndarray, np.ndarray],
    domain: np.ndarray,
    rows_f: np.ndarray,
    cols_f: np.ndarray,
    *,
    wrap: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly read two co-located bands at fractional cell positions.

    Args:
        fields: The two bands to read, same shape, indexed `[row, col]`.
        domain: True where a cell holds data, as `is_no_data` defines it.
        rows_f: Fractional row positions, where 0.0 is the centre of row 0.
        cols_f: Fractional column positions, measured the same way.
        wrap: Whether the column axis closes on itself, so the column after the last is the
            first. Only the columns wrap; latitude has no equivalent.

    Returns:
        The two interpolated components and a mask that is True only where the position is
        finite, the whole 2x2 stencil holds data, and -- unless `wrap` is set -- that
        stencil lies inside the raster. With `wrap` the column half of that test is
        dropped, because the stencil closes modularly rather than running out. Values
        where the mask is False are arithmetic on clamped indices -- a non-finite position
        is read at index 0 -- and carry no meaning: a caller must read the mask before the
        values.
    """
    rows, cols = domain.shape
    # A NaN position reaches here when a previous step read a NaN cell: the mask below
    # reports it unusable, but casting NaN to an integer index first emits a bare
    # `RuntimeWarning: invalid value encountered in cast`. Send the non-finite ones to a
    # valid index -- the mask discards their values either way.
    finite = np.isfinite(rows_f) & np.isfinite(cols_f)
    if wrap:
        # On a global grid the column after the last is the first, so the east stencil
        # closes instead of running out. Only the column axis wraps -- latitude has no
        # equivalent, a parcel leaving the north edge really has left the data.
        cols_f = np.where(finite, np.mod(cols_f, cols), cols_f)
    safe_rows = np.where(finite, rows_f, 0.0)
    safe_cols = np.where(finite, cols_f, 0.0)
    # `trace_streamlines` refuses a raster smaller than 2x2, so `rows - 2` and
    # `cols - 2` are never negative here and the clamp needs no `max(..., 0)` floor.
    row_0 = np.clip(np.floor(safe_rows).astype(np.int64), 0, rows - 2)
    if wrap:
        # The column after the last IS the first on a global grid, so the stencil closes
        # round rather than running out. Modular, not clamped: a clamp would read columns
        # (cols-2, cols-1) at the antimeridian instead of (cols-1, 0).
        col_0 = np.mod(np.floor(safe_cols).astype(np.int64), cols)
    else:
        col_0 = np.clip(np.floor(safe_cols).astype(np.int64), 0, cols - 2)
    inside = (rows_f >= 0.0) & (rows_f <= rows - 1.0)
    if not wrap:
        inside = inside & (cols_f >= 0.0) & (cols_f <= cols - 1.0)
    d_row = rows_f - row_0
    d_col = cols_f - col_0
    weights = (
        (1.0 - d_row) * (1.0 - d_col),
        (1.0 - d_row) * d_col,
        d_row * (1.0 - d_col),
        d_row * d_col,
    )
    corners = ((0, 0), (0, 1), (1, 0), (1, 1))
    col_of = (
        (lambda d_c: np.mod(col_0 + d_c, cols)) if wrap else (lambda d_c: col_0 + d_c)
    )
    usable = inside & finite
    for d_r, d_c in corners:
        usable = usable & domain[row_0 + d_r, col_of(d_c)]
    read = []
    for field in fields:
        total = np.zeros(rows_f.shape, dtype="float64")
        for weight, (d_r, d_c) in zip(weights, corners):
            total = total + weight * field[row_0 + d_r, col_of(d_c)]
        read.append(total)
    return read[0], read[1], usable


def _world_to_fractional_cell(
    geotransform: tuple[float, ...], x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map world coordinates to fractional cell positions, rotation included.

    A thin shift over `GeoTransform.invert`, which is already vectorised and already
    raises on a singular transform. The only thing added here is the half-cell offset:
    `invert` measures from each cell's top-left corner, the tracer measures from its
    centre, so every component is its value less 0.5.

    Args:
        geotransform: The dataset's GDAL geotransform.
        x: World x coordinates.
        y: World y coordinates.

    Returns:
        Fractional column and row positions measured from each cell's CENTRE, so 0.0 is
        the middle of the first cell. Always arrays, since `invert` answers a scalar with a
        one-element array.

    Raises:
        ValueError: If the geotransform is not invertible, raised by `GeoTransform.invert`.
    """
    cols, rows = GeoTransform(*geotransform).invert(x, y)
    position = (np.asarray(cols) - 0.5, np.asarray(rows) - 0.5)
    return position


def _integrate_paths(
    velocity: Callable[
        [np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray, np.ndarray]
    ],
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    count: int,
    seconds_per_step: float,
    start_time: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carry every parcel forward with fourth-order Runge-Kutta, together.

    One array-wide step per iteration rather than one parcel at a time, so a field with
    200 seeds costs 200-wide arithmetic rather than 200 passes. A parcel stops when any
    of the four stages, or the landing position, falls outside the usable domain; its
    position is then frozen and its vertex count stops growing, which is how a path keeps
    what it traced before it stopped.

    Args:
        velocity: Returns `(dx, dy, usable)` in CRS units per second at the given
            positions and moment. A steady field ignores the moment.
        x_pos: Starting x coordinates, one per parcel.
        y_pos: Starting y coordinates, one per parcel.
        count: How many steps to integrate.
        seconds_per_step: The step, in seconds. Negative traces the flow backwards.
        start_time: The moment the first vertex sits at, in the units the `velocity`
            callable reads.

    Returns:
        tuple: `(track_x, track_y, vertices)` -- the position history as
        `(parcel, step)` arrays, and how many leading vertices of each row are real.
    """
    moment = start_time
    _, _, alive = velocity(x_pos, y_pos, moment)
    history_x = [x_pos.copy()]
    history_y = [y_pos.copy()]
    vertices = np.ones(x_pos.size, dtype="int64")
    half = seconds_per_step / 2
    for _ in range(count):
        # Every parcel steps together, so the stage time is one scalar for all of them.
        # A steady field's closure ignores it and the four stages collapse to the
        # autonomous scheme, bit for bit -- which is what keeps `trace_streamlines`
        # unchanged by this argument.
        k1_x, k1_y, ok_1 = velocity(x_pos, y_pos, moment)
        k2_x, k2_y, ok_2 = velocity(
            x_pos + k1_x * half, y_pos + k1_y * half, moment + half
        )
        k3_x, k3_y, ok_3 = velocity(
            x_pos + k2_x * half, y_pos + k2_y * half, moment + half
        )
        k4_x, k4_y, ok_4 = velocity(
            x_pos + k3_x * seconds_per_step,
            y_pos + k3_y * seconds_per_step,
            moment + seconds_per_step,
        )
        next_x = x_pos + (k1_x + 2 * k2_x + 2 * k3_x + k4_x) * seconds_per_step / 6
        next_y = y_pos + (k1_y + 2 * k2_y + 2 * k3_y + k4_y) * seconds_per_step / 6
        _, _, ok_landing = velocity(next_x, next_y, moment + seconds_per_step)
        moved = alive & ok_1 & ok_2 & ok_3 & ok_4 & ok_landing
        x_pos = np.where(moved, next_x, x_pos)
        y_pos = np.where(moved, next_y, y_pos)
        alive = moved
        vertices = vertices + moved
        history_x.append(x_pos.copy())
        history_y.append(y_pos.copy())
        moment = moment + seconds_per_step
        if not alive.any():
            # Every parcel has stopped; the remaining steps would append identical frozen
            # positions that the per-path vertex counts already exclude.
            break
    tracks = (np.stack(history_x, axis=1), np.stack(history_y, axis=1), vertices)
    return tracks


def _paths_to_geometry(
    track_x: np.ndarray,
    track_y: np.ndarray,
    vertices: np.ndarray,
    seconds_per_step: float,
) -> tuple[list[LineString], list[list[float]]]:
    """Turn the integrated position history into lines and their vertex timestamps.

    A parcel that could not take its first step has only its start, which is not a line,
    so it is dropped rather than emitted as a one-point geometry.

    Args:
        track_x: Position history, `(parcel, step)`.
        track_y: The matching y history.
        vertices: How many leading entries of each row are real.
        seconds_per_step: The step, in seconds, used to stamp each vertex.

    Returns:
        tuple: The `LineString`s, and one timestamp list per line -- seconds since that
        path started, one value per vertex.
    """
    lines: list[LineString] = []
    stamps: list[list[float]] = []
    for index, kept in enumerate(vertices.tolist()):
        if kept < 2:
            continue
        lines.append(
            LineString(np.column_stack([track_x[index, :kept], track_y[index, :kept]]))
        )
        stamps.append([round(step * seconds_per_step, 9) for step in range(kept)])
    return lines, stamps


def _align_staggered_shape(
    shape: tuple[int, ...], grid: tuple[int, int]
) -> tuple[int, int] | None:
    """Whether a pre-read component's shape can be brought onto a dataset's grid.

    Args:
        shape: The array's own shape.
        grid: The dataset's `(rows, columns)`.

    Returns:
        tuple | None: `shape` when it is 2-D and either equals `grid` or is a single
        Arakawa-C stagger of it (one row or one column longer), otherwise `None`.
    """
    rows, columns = grid
    if len(shape) != 2:
        acceptable = None
    elif shape in {(rows, columns), (rows, columns + 1), (rows + 1, columns)}:
        acceptable = (shape[0], shape[1])
    else:
        acceptable = None
    return acceptable


def _align_staggered(
    u_arr: np.ndarray, v_arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bring a staggered u/v pair onto the cells they share.

    Arakawa-C output -- WRF among others -- stores the eastward component on the cell's
    east/west faces and the northward one on its north/south faces, so `u` carries one
    extra column and `v` one extra row. Averaging each component across the axis it is
    staggered on moves both to the cell centres, which is where a bilinear read expects
    them.

    Args:
        u_arr: The eastward component, `(rows, cols)` or one column wider.
        v_arr: The northward component, `(rows, cols)` or one row taller.

    Returns:
        tuple: The two components on a common grid. A pair that already agrees is
        returned unchanged.

    Raises:
        ValueError: If the shapes differ by anything other than the one-cell stagger.
    """
    if u_arr.shape == v_arr.shape:
        aligned = (u_arr, v_arr)
    elif (
        u_arr.shape[-1] == v_arr.shape[-1] + 1
        and v_arr.shape[-2] == u_arr.shape[-2] + 1
    ):
        aligned = (
            0.5 * (u_arr[..., :, :-1] + u_arr[..., :, 1:]),
            0.5 * (v_arr[..., :-1, :] + v_arr[..., 1:, :]),
        )
    else:
        raise ValueError(
            f"u and v must share a grid or differ by a single Arakawa-C stagger; got "
            f"u{u_arr.shape} and v{v_arr.shape}."
        )
    return aligned


def _wrap_longitude(
    x_pos: np.ndarray, geotransform: tuple[float, ...], columns: int
) -> np.ndarray:
    """Fold longitudes back inside a global grid's own span.

    A parcel leaving the east edge of a grid that covers the whole globe has not left the
    data -- it is at the west edge. Without this a path simply stops at the antimeridian,
    which #1894 accepted and #1909 does not.

    Args:
        x_pos: Longitudes, in the grid's units.
        geotransform: The dataset's geotransform.
        columns: How many columns the grid has.

    Returns:
        The same longitudes folded into `[origin, origin + span)`.
    """
    x_origin, cell_x = geotransform[0], geotransform[1]
    span = abs(cell_x) * columns
    wrapped = x_origin + np.mod(np.asarray(x_pos, dtype="float64") - x_origin, span)
    return wrapped


def _time_bracket(times: np.ndarray, moment: float) -> tuple[int, int, float]:
    """The two time steps a moment falls between, and how far it is along.

    Args:
        times: When each step holds, ascending.
        moment: The moment to locate, in the same units.

    Returns:
        tuple: `(lower, upper, weight)` -- the indices either side and the fraction from
        the lower one, so a reader is `(1 - weight) * lower + weight * upper`. Outside the
        covered span both indices are the nearer end and the weight is 0.0, which holds
        that end.
    """
    upper = int(np.searchsorted(times, moment, side="right"))
    if upper <= 0:
        bracket = (0, 0, 0.0)
    elif upper >= times.size:
        bracket = (times.size - 1, times.size - 1, 0.0)
    else:
        span = times[upper] - times[upper - 1]
        bracket = (upper - 1, upper, float((moment - times[upper - 1]) / span))
    return bracket


def _metres_per_degree(
    latitude: np.ndarray, semi_major: float, eccentricity_squared: float
) -> tuple[np.ndarray, np.ndarray]:
    """Ground metres spanned by one degree of longitude and of latitude.

    Args:
        latitude: Latitudes in degrees.
        semi_major: The ellipsoid's semi-major axis, in metres.
        eccentricity_squared: The ellipsoid's first eccentricity squared.

    Returns:
        Metres per degree of longitude and metres per degree of latitude, each at the
        matching entry of `latitude`. On WGS84 at 60 degrees north these are 55,799 m
        and 111,412 m; the spherical shortcut `a * cos(lat)` would give 55,660 m, a
        0.25 % error that is large enough to miss a metre-level assertion.
    """
    radians = np.radians(latitude)
    curvature = 1.0 - eccentricity_squared * np.sin(radians) ** 2
    prime_vertical = semi_major / np.sqrt(curvature)
    meridional = semi_major * (1.0 - eccentricity_squared) / curvature**1.5
    per_degree = (
        np.radians(1.0) * prime_vertical * np.cos(radians),
        np.radians(1.0) * meridional,
    )
    return per_degree


class _Vector(_Engine["Dataset"]):
    """Raster-to-vector operations on a Dataset.

    Owns vectorization, clustering, contouring and translate. Accessed as ``ds.vector``;
    the same-named facades on ``Dataset`` were removed at 0.90.0 (#1645), so the engine is now
    the only spelling.
    """

    def _band_to_polygon(self, band: int, col_name: str) -> GeoDataFrame:
        gdal_band = self._ds.raster.GetRasterBand(band + 1)
        srs = sr_from_wkt(self._ds.crs)

        # Build the OGR DataSource directly â€” FeatureCollection.create_ds
        # was deleted because it exposed ogr.DataSource on the public API.
        # Here the DataSource is purely local scratch space for gdal.Polygonize.
        dst_ds = ogr.GetDriverByName("MEM").CreateDataSource("memData")
        if dst_ds is None:
            raise RuntimeError("Failed to create in-memory OGR DataSource")
        dst_layer = dst_ds.CreateLayer(col_name, srs=srs)
        dtype = gdal_to_ogr_dtype(self._ds.raster)
        new_field = ogr.FieldDefn(col_name, dtype)
        dst_layer.CreateField(new_field)
        gdal.Polygonize(gdal_band, gdal_band, dst_layer, 0, [], callback=None)

        return _feature_ogr.datasource_to_gdf(dst_ds)

    def contour(
        self,
        *,
        interval: float | None = None,
        fixed_levels: list[float] | None = None,
        base: float = 0.0,
        band: int = 0,
        attribute: str = "elev",
        polygonize: bool = False,
    ) -> FeatureCollection:
        """Trace iso-value contours from a raster band into a vector layer.

        The GDAL-native equivalent of ``gdal_contour``: it walks one band of the
        raster and emits either contour *lines* at each level (the default) or
        filled contour *polygons* between successive levels (``polygonize=True``).
        Levels are set either by a regular ``interval`` (anchored at ``base``) or
        by an explicit ``fixed_levels`` list — supply exactly one of the two.

        Args:
            interval (float | None):
                Spacing between contour levels, anchored at ``base`` (e.g.
                ``interval=10`` with ``base=0`` yields levels …, -10, 0, 10, …).
                Mutually exclusive with ``fixed_levels``.
            fixed_levels (list[float] | None):
                Explicit list of levels to contour. Mutually exclusive with
                ``interval``.
            base (float):
                The level the regular ``interval`` is anchored to. Ignored when
                ``fixed_levels`` is given. Defaults to ``0.0``.
            band (int):
                Zero-based index of the band to contour. Defaults to ``0``.
            attribute (str):
                Name of the elevation attribute written to each feature. In
                ``polygonize`` mode two columns ``<attribute>_min`` and
                ``<attribute>_max`` are written instead. Defaults to ``"elev"``.
            polygonize (bool):
                When ``True`` emit filled polygons between levels rather than
                contour lines. Defaults to ``False``.

        Returns:
            FeatureCollection:
                A :class:`~pyramids.feature.FeatureCollection` of contour
                ``LineString`` features (or ``Polygon`` features when
                ``polygonize=True``), carrying the source CRS and the elevation
                attribute(s). An empty collection is returned when no contours
                are produced.

        Raises:
            ValueError: Neither or both of ``interval`` / ``fixed_levels`` were
                given, ``interval`` is non-positive, ``fixed_levels`` is empty,
                or ``band`` is out of range.

        Examples:
            - Contour a west-to-east elevation ramp at a regular interval and
              inspect the levels produced:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.tile(np.arange(10, dtype="float32"), (10, 1))
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     geo_ref=GeoReference(top_left_corner=(0, 10), cell_size=1.0, epsg=4326),
                ... )
                >>> contours = ds.vector.contour(interval=2.0)
                >>> sorted(contours["elev"].tolist())
                [2.0, 4.0, 6.0, 8.0]
                >>> contours.geometry.geom_type.unique().tolist()
                ['LineString']

                ```
            - Request explicit levels and read back how many lines were traced:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> arr = np.tile(np.arange(10, dtype="float32"), (10, 1))
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     geo_ref=GeoReference(top_left_corner=(0, 10), cell_size=1.0, epsg=4326),
                ... )
                >>> contours = ds.vector.contour(fixed_levels=[3.0, 5.0, 7.0])
                >>> len(contours)
                3

                ```
        """
        if (interval is None) == (fixed_levels is None):
            raise ValueError(
                "provide exactly one of interval or fixed_levels (got "
                f"interval={interval!r}, fixed_levels={fixed_levels!r})."
            )
        if interval is not None and interval <= 0:
            raise ValueError(f"interval must be positive, got {interval!r}.")
        if fixed_levels is not None and len(fixed_levels) == 0:
            raise ValueError("fixed_levels must contain at least one level.")
        validate_band_index(band, self._ds.band_count)

        gdal_band = self._ds.raster.GetRasterBand(band + 1)
        srs = sr_from_wkt(self._ds.crs)
        geom_type = ogr.wkbPolygon if polygonize else ogr.wkbLineString

        dst_ds = ogr.GetDriverByName("MEM").CreateDataSource("contourData")
        if dst_ds is None:
            raise RuntimeError("Failed to create in-memory OGR DataSource")
        dst_layer = dst_ds.CreateLayer("contour", srs=srs, geom_type=geom_type)
        dst_layer.CreateField(ogr.FieldDefn("id", ogr.OFTInteger))

        options = ["ID_FIELD=0"]
        if polygonize:
            dst_layer.CreateField(ogr.FieldDefn(f"{attribute}_min", ogr.OFTReal))
            dst_layer.CreateField(ogr.FieldDefn(f"{attribute}_max", ogr.OFTReal))
            options += ["POLYGONIZE=YES", "ELEV_FIELD_MIN=1", "ELEV_FIELD_MAX=2"]
        else:
            dst_layer.CreateField(ogr.FieldDefn(attribute, ogr.OFTReal))
            options.append("ELEV_FIELD=1")

        if interval is not None:
            options += [f"LEVEL_INTERVAL={interval}", f"LEVEL_BASE={base}"]
        else:
            # The exactly-one-of guard above proves fixed_levels is not None here.
            assert fixed_levels is not None
            options.append("FIXED_LEVELS=" + ",".join(str(lvl) for lvl in fixed_levels))

        no_data_value = gdal_band.GetNoDataValue()
        if no_data_value is not None:
            options.append(f"NODATA={no_data_value}")

        gdal.ContourGenerateEx(gdal_band, dst_layer, options=options)

        return FeatureCollection(_feature_ogr.datasource_to_gdf(dst_ds))

    def _check_trace_arguments(
        self,
        duration: float,
        step: float | None,
        seeds: int | FeatureCollection | GeoDataFrame,
        u_band: int,
        v_band: int,
    ) -> None:
        """Refuse the arguments and raster shapes `trace_streamlines` cannot integrate.

        Separated from the method so the integration reads as one sequence rather than a
        preamble of guards; each check states the value it rejected.

        Args:
            duration: Seconds to follow each parcel.
            step: Seconds between vertices, or `None` to choose one.
            seeds: A point frame, or how many random starts to place.
            u_band: Index of the eastward component.
            v_band: Index of the northward component.

        Raises:
            ValueError: If `duration` or `step` is not positive, if `seeds` is a count that
                is not positive, if either band index is out of range, if the dataset has no
                CRS, or if the raster is smaller than the 2x2 bilinear stencil.
        """
        if duration <= 0:
            raise ValueError(f"duration must be positive, got {duration!r}.")
        if step is not None and step <= 0:
            raise ValueError(f"step must be positive, got {step!r}.")
        if isinstance(seeds, (int, np.integer)) and seeds <= 0:
            raise ValueError(f"seeds must be a positive count, got {seeds!r}.")
        validate_band_index(u_band, self._ds.band_count, name="u_band")
        validate_band_index(v_band, self._ds.band_count, name="v_band")
        if not self._ds.crs:
            raise ValueError(
                "tracing needs a CRS to convert metres per second into ground "
                "movement; this dataset declares none."
            )
        if self._ds.rows < 2 or self._ds.columns < 2:
            raise ValueError(
                "bilinear interpolation needs a 2x2 stencil, so tracing needs at least "
                f"two rows and two columns; this raster is "
                f"{self._ds.rows}x{self._ds.columns}."
            )

    def _place_seeds(
        self,
        seeds: int | FeatureCollection | GeoDataFrame,
        domain: np.ndarray,
        transform: tuple[float, ...],
        rng: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Resolve `seeds` into the world coordinates each path starts from.

        Two shapes, and they need opposite treatment: a count is drawn from the cells that
        hold data and mapped forward through the geotransform, while a frame already holds
        map coordinates and needs its own CRS honoured instead.

        Args:
            seeds: A point frame, or how many random starts to place on data cells.
            domain: True where a cell holds data; random starts are drawn from these.
            transform: The dataset's geotransform, used for the forward map.
            rng: Seed for the random draw, so a call can be repeated.

        Returns:
            tuple: The starting x and y coordinates, in the dataset's CRS.

        Raises:
            ValueError: If `seeds` is a frame that holds no point geometry.
        """
        if isinstance(seeds, (int, np.integer)):
            generator = np.random.default_rng(rng)
            rows_valid, cols_valid = np.nonzero(domain)
            picked = generator.choice(
                rows_valid.size, size=min(seeds, rows_valid.size), replace=False
            )
            # The forward map needs the rotation terms as much as the inverse does.
            # `apply(center=True)` is the repo's own vectorised, rotation-aware version and
            # documents `center` as "cell centres rather than the top-left corner".
            x_pos, y_pos = GeoTransform(*transform).apply(
                cols_valid[picked], rows_valid[picked], center=True
            )
        else:
            frame = GeoDataFrame(seeds)
            points = frame.geometry
            if points.empty or not (points.geom_type == "Point").all():
                raise ValueError(
                    "seeds must be a frame of point geometries, or a positive count."
                )
            x_pos = points.x.to_numpy(dtype="float64")
            y_pos = points.y.to_numpy(dtype="float64")
            # Read the seeds in the CRS they declare, not in the raster's. Same policy and
            # same helper as `sample` (#H2 of its own review round): adopt the frame's CRS
            # when it has one, leave a CRS-less frame alone, and reproject into the raster's
            # before any of these numbers are treated as map coordinates.
            seeds_crs = self._ds.analysis._resolve_points_crs(frame, None)
            target = require_crs_spec(
                self._ds.epsg, self._ds.crs, "seeds given in another CRS"
            )
            if seeds_crs is not None and not crs_equal(seeds_crs, target):
                reprojected_x, reprojected_y = reproject_coordinates(
                    x_pos.tolist(),
                    y_pos.tolist(),
                    from_crs=seeds_crs,
                    to_crs=target,
                    precision=None,
                )
                x_pos = np.asarray(reprojected_x, dtype="float64")
                y_pos = np.asarray(reprojected_y, dtype="float64")
        placed = (
            np.asarray(x_pos, dtype="float64"),
            np.asarray(y_pos, dtype="float64"),
        )
        return placed

    def _crs_scaling(
        self,
        crs: CRS,
        geographic: bool,
        transform: tuple[float, ...],
        domain: np.ndarray,
    ) -> tuple[float, float, float]:
        """The ellipsoid terms and the cell's metric size a tracer needs.

        Shared by `trace_streamlines` and `trace_particles` so the two cannot disagree
        about how metres per second become ground movement.

        Args:
            crs: The dataset's CRS.
            geographic: Whether that CRS is geographic.
            transform: The dataset's geotransform.
            domain: The data mask, read for its row count only.

        Returns:
            tuple: `(semi_major, eccentricity_squared, metres_per_cell_unit)`. The first
            two are zero on a projected CRS, where they are unused.

        Raises:
            ValueError: If the CRS is geographic but declares no ellipsoid.
        """
        _, _, _, y_origin, _, cell_y = transform
        if geographic:
            ellipsoid = crs.ellipsoid
            if (
                ellipsoid is None
            ):  # pragma: no cover - every real geographic CRS has one
                raise ValueError(
                    f"the CRS {crs.name!r} is geographic but declares no ellipsoid, so a "
                    "speed in metres per second cannot be turned into degrees."
                )
            semi_major = ellipsoid.semi_major_metre
            semi_minor = ellipsoid.semi_minor_metre
            eccentricity_squared = 1.0 - (semi_minor * semi_minor) / (
                semi_major * semi_major
            )
            # Metres per degree of LATITUDE is the stable choice for the cell's metric
            # size: the longitude figure collapses to zero at a pole, which on a global
            # grid would drive the default step to zero.
            mid_latitude = y_origin + 0.5 * cell_y * domain.shape[0]
            _, per_degree_latitude = _metres_per_degree(
                np.asarray(mid_latitude, dtype="float64"),
                semi_major,
                eccentricity_squared,
            )
            scaling = (semi_major, eccentricity_squared, float(per_degree_latitude))
        else:
            scaling = (0.0, 0.0, float(crs.axis_info[0].unit_conversion_factor))
        return scaling

    def _check_particle_arguments(
        self,
        u_bands: Sequence[int | np.ndarray],
        v_bands: Sequence[int | np.ndarray],
        times: Sequence[float],
        duration: float,
        step: float | None,
        seeds: int | FeatureCollection | GeoDataFrame,
    ) -> None:
        """Refuse the time-step arguments `trace_particles` cannot integrate.

        The band and raster checks `trace_streamlines` already performs are reused on the
        first step's pair; what is new here is the shape of the time axis.

        Args:
            u_bands: One eastward band index per time step.
            v_bands: One northward band index per time step.
            times: When each step holds, in seconds.
            duration: Seconds to follow each parcel, either sign.
            step: Seconds between vertices, or `None`.
            seeds: A point frame, or how many random starts to place.

        Raises:
            ValueError: If the three sequences disagree in length, if fewer than two
                steps are given, if `times` does not ascend, if `duration` is zero, or if
                any check `trace_streamlines` applies fails.
        """
        steps = len(times)
        if not (len(u_bands) == len(v_bands) == steps):
            raise ValueError(
                "u_bands, v_bands and times must be the same length; got "
                f"{len(u_bands)}, {len(v_bands)} and {steps}."
            )
        if steps < 2:
            raise ValueError(
                f"tracing a changing flow needs at least two time steps, got {steps}; "
                "use trace_streamlines for a steady flow."
            )
        moments = np.asarray(times, dtype="float64")
        if not np.all(np.diff(moments) > 0):
            raise ValueError(f"times must ascend, got {list(times)!r}.")
        if duration == 0:
            raise ValueError(
                "duration must be non-zero; a negative value traces the flow backwards."
            )
        # Reuse the shared guards on one representative pair, then widen to every band.
        # A component given as an array was read by the caller and has no band index to
        # check, so band 0 stands in for the shared guards -- which care about the raster,
        # the CRS and the seeds, none of which depend on which band was named.
        indices = [b for b in (*u_bands, *v_bands) if isinstance(b, (int, np.integer))]
        # Every index under the same name FIRST, so the message does not depend on which
        # step holds the bad one. `_check_trace_arguments` validates its own two arguments
        # as `u_band`/`v_band`, which `trace_particles` does not have: a bad index in step
        # 0 used to report `u_band=9` and one in a later step `a flow band=9`. A
        # representative that has already passed cannot trip it, so what it reports now is
        # only the raster, CRS and seed guards.
        for band in indices:
            validate_band_index(int(band), self._ds.band_count, name="a flow band")
        representative = indices[0] if indices else 0
        self._check_trace_arguments(
            abs(duration), step, seeds, representative, representative
        )

    def _read_component(
        self, component: int | np.integer | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One time step's component and its data mask, from a band or an array.

        A band index is read through `_domain_read`, which judges the mask in stored units
        so a packed sentinel is not mistaken for a measurement. An array has already been
        read by the caller, so its mask comes from the dataset's declared sentinel and from
        finiteness -- which is the only way a staggered pair can be traced at all, since a
        GDAL raster has one size for every band and `u` and `v` differ in shape.

        Args:
            component: A zero-based band index, or a 2-D array already read.

        Returns:
            tuple: `(values, mask)` -- the component, and True where it holds data.
        """
        if isinstance(component, (int, np.integer)):
            values, mask = self._ds.analysis._domain_read(int(component))
            read = (np.asarray(values), np.asarray(mask))
        else:
            values = np.asarray(component, dtype="float64")
            declared_no_data = (
                self._ds.no_data_value[0] if self._ds.no_data_value else None
            )
            mask = np.isfinite(values)
            if declared_no_data is not None:
                # The STORAGE tolerance, matching `_domain_read` in the band arm.
                # `is_no_data` carries an operational `rtol=0.001`, which made a relative
                # band around the sentinel no-data: `-9995.0` was a gap here and data
                # there, on identical numbers. `base/_domain.py` states the rule -- use the
                # storage tolerance wherever the answer decides what a reader draws, counts
                # or writes -- and a tracer deciding where a path ends is such a reader.
                mask = mask & ~is_stored_no_data(values, declared_no_data)
            read = (values, mask)
        return read

    def _read_flow_stack(
        self,
        u_bands: Sequence[int | np.ndarray],
        v_bands: Sequence[int | np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read every time step's components, aligned and masked as one stack.

        Args:
            u_bands: One eastward band index per time step.
            v_bands: One northward band index per time step.

        Returns:
            tuple: `(u_stack, v_stack, domain)` -- the components as `(step, rows, cols)`
            and the cells that hold real data at EVERY step. A gap at any step is a gap
            throughout, because a parcel may pass through that cell at any moment.

        Raises:
            ValueError: If a pre-read component is not the dataset's grid or a single
                Arakawa-C stagger of it, if `u` and `v` disagree with each other by
                anything but that stagger, or if the whole stack is no-data.
        """
        u_fields: list[np.ndarray] = []
        v_fields: list[np.ndarray] = []
        domain: np.ndarray | None = None
        grid = (self._ds.rows, self._ds.columns)
        for step, (u_band, v_band) in enumerate(zip(u_bands, v_bands)):
            # A pre-read pair is checked against the carrier's own grid BEFORE anything
            # unpacks it. Downstream takes the field's bounds from `domain.shape` while
            # positions come from the geotransform, so a mismatched stack silently
            # describes a different grid: an oversized one traced a path clean off the
            # raster, an undersized one returned an empty collection, and a 3-D array --
            # one dropped index from the documented `read_array()[step, level]` -- died on
            # "too many values to unpack". One check covers all of them.
            for name, component in (("u", u_band), ("v", v_band)):
                if isinstance(component, (int, np.integer)):
                    continue
                shape = np.asarray(component).shape
                if _align_staggered_shape(shape, grid) is None:
                    raise ValueError(
                        f"the {name} array for step {step} has shape {shape}, which does "
                        f"not match the dataset grid {grid}; a pre-read component must be "
                        "2-D and either that grid or a single Arakawa-C stagger of it."
                    )
            u_raw, u_domain = self._read_component(u_band)
            v_raw, v_domain = self._read_component(v_band)
            u_arr, v_arr = _align_staggered(
                np.asarray(u_raw).astype("float64"), np.asarray(v_raw).astype("float64")
            )
            # BOTH aligned masks, ANDed. Dropping the `v` one let a `-9999` in `v`
            # integrate as a real northward velocity: `_domain_read` returns physical
            # values with the sentinel still a number, so `isfinite` does not catch it,
            # and `np.hypot` then reports it as the fastest cell in the field. This
            # mirrors `trace_streamlines`, which ANDs `u_domain & v_domain`.
            u_step_domain, v_step_domain = _align_staggered(
                u_domain.astype("float64"), v_domain.astype("float64")
            )
            finite = (
                (u_step_domain >= 1.0)
                & (v_step_domain >= 1.0)
                & np.isfinite(u_arr)
                & np.isfinite(v_arr)
            )
            domain = finite if domain is None else (domain & finite)
            u_fields.append(u_arr)
            v_fields.append(v_arr)
        if domain is None or not domain.any():
            raise ValueError(
                "every cell of the u/v stack is no-data; there is nothing to trace."
            )
        return np.stack(u_fields), np.stack(v_fields), domain

    def _particle_step(
        self,
        step: float | None,
        duration: float,
        u_stack: np.ndarray,
        v_stack: np.ndarray,
        domain: np.ndarray,
        transform: tuple[float, ...],
        metres_per_cell_unit: float,
    ) -> float:
        """Seconds per vertex: the caller's, or half a cell at the fastest moment.

        Args:
            step: The caller's step, or `None` to choose one.
            duration: Seconds to follow each parcel, either sign.
            u_stack: The eastward component per time step.
            v_stack: The northward component per time step.
            domain: True where every step holds data.
            transform: The dataset's geotransform.
            metres_per_cell_unit: Ground metres in one CRS unit.

        Returns:
            float: A positive step length. The sign of the travel comes from `duration`.
        """
        if step is not None:
            chosen = float(step)
        else:
            speed = np.hypot(u_stack, v_stack)
            fastest = float(speed[:, domain].max())
            _, cell_x, row_rotation, _, col_rotation, cell_y = transform
            cell_span = min(
                float(np.hypot(cell_x, col_rotation)),
                float(np.hypot(row_rotation, cell_y)),
            )
            chosen = (
                abs(duration)
                if fastest <= 0.0
                else 0.5 * cell_span * metres_per_cell_unit / fastest
            )
        return chosen

    def trace_particles(
        self,
        u_bands: Sequence[int | np.ndarray],
        v_bands: Sequence[int | np.ndarray],
        times: Sequence[float],
        *,
        seeds: int | FeatureCollection | GeoDataFrame = 200,
        duration: float,
        step: float | None = None,
        rng: int | None = None,
        wrap: bool | None = None,
    ) -> FeatureCollection:
        """Trace the path a particle takes through a flow that changes in time.

        The unsteady counterpart of `trace_streamlines`: that method reads one pair of
        bands and every parcel sees the same components however long it travels, while
        this one reads a pair per time step and interpolates linearly between them as
        well as between cells. The difference is not a refinement. An eastward flow
        growing evenly from 0 to 10 m/s over an hour carries a parcel 0 km by the first
        time step alone, 36 km by the last alone, and 18 km following the flow as it
        changes.

        Each step is fourth-order Runge-Kutta over the interpolated components, with the
        stages taken at the moments the scheme requires -- `t`, `t + h/2`, `t + h` --
        rather than all at one time. A path ends where its stencil reaches a gap or the
        grid runs out, as in `trace_streamlines`, and additionally where `times` runs out.

        On a geographic CRS the components become degrees at each parcel's own latitude;
        on a projected CRS they are applied in grid units, exactly as `trace_streamlines`
        documents.

        Args:
            u_bands: The eastward component at each time step: one band index per step,
                or one already-read 2-D array per step. Arrays are what a staggered product
                needs -- a GDAL raster has a single size for every band, so a WRF `U` of
                (60, 74) and `V` of (61, 73) cannot be two bands of one dataset. Given
                arrays, this dataset supplies the georeferencing and they supply the field.
            v_bands: The northward component, the same length, order and form. A pair
                staggered Arakawa-C style -- `u` one column wider, `v` one row taller -- is
                averaged onto the shared cells first.
            times: When each step holds, in seconds, ascending. A forward trace starts at
                the first entry; a backward one starts at the last and walks down.
            seeds: Where paths start: a point `FeatureCollection` / `GeoDataFrame`, or how
                many to place at random on cells that hold data, capped at the number of
                such cells (a `numpy` integer counts). A frame's declared CRS is adopted
                and reprojected into the raster's, as in `trace_streamlines`.
            duration: How long to follow each parcel, in seconds. **Negative follows the
                flow backwards**, to show where something came from.
            step: Seconds between vertices. `None` moves the fastest parcel about half a
                cell, measured on the fastest time step.
            rng: Seed for the random starts, so a call can be repeated.
            wrap: Whether a path crossing the grid's longitude seam continues instead of
                stopping. `None` decides from the data: a geographic CRS whose columns close
                the globe wraps, anything else does not. "Closes the globe" is measured
                against the cell size -- the east edge must meet the west edge to within
                half a cell -- so a near-global grid that is several cells short does not
                wrap, whatever its resolution. A crossing path's longitudes are
                returned **unwrapped** -- they keep counting past the seam, so a path
                leaving a 0..360 grid at 359.5 reads 360.5 rather than 0.5. That keeps the
                returned line continuous and its length, bounds and rendering correct; fold
                the coordinates yourself if a caller needs them inside the window.

        Returns:
            FeatureCollection: One `LineString` per path in the dataset's CRS, with a
            `timestamps` column holding the seconds since that path started -- one value
            per vertex, negative when tracing backwards. The same shape
            `trace_streamlines` returns, which is what `WebMap.trips()` reads.

        Raises:
            ValueError: If `u_bands`, `v_bands` and `times` are not the same length or
                hold fewer than two steps, if `times` does not ascend, if `duration` is
                zero, if `step` is not positive, if `seeds` is a count that is not
                positive or a frame holding no point geometry, if a band index is out of
                range, if the dataset has no CRS, if the raster is smaller than 2x2, if
                the u/v pair is no-data everywhere, if an explicit `step` would need more
                than 20,000 steps to cover `duration`, if a pre-read component is not this
                dataset's grid or a single Arakawa-C stagger of it, or if `u` and `v`
                disagree with each other by anything but that stagger.

        Examples:
            - A flow that triples between two time steps carries a parcel the average:
                ```python
                >>> import numpy as np
                >>> from geopandas import GeoDataFrame
                >>> from shapely.geometry import Point
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> rows = cols = 40
                >>> arr = np.stack([
                ...     np.full((rows, cols), 5.0), np.full((rows, cols), 15.0),
                ...     np.zeros((rows, cols)), np.zeros((rows, cols)),
                ... ])
                >>> flow = Dataset.from_array(
                ...     arr=arr,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 40000.0), cell_size=1000.0, epsg=32633
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> seed = GeoDataFrame(geometry=[Point(2000.0, 20000.0)], crs="EPSG:32633")
                >>> paths = flow.vector.trace_particles(
                ...     u_bands=[0, 1], v_bands=[2, 3], times=[0.0, 3600.0],
                ...     seeds=seed, duration=3600.0,
                ... )
                >>> coords = paths.geometry.iloc[0].coords
                >>> round(coords[-1][0] - coords[0][0])
                36000

                ```
            - Tracing backwards reports where a parcel came from:
                ```python
                >>> import numpy as np
                >>> from geopandas import GeoDataFrame
                >>> from shapely.geometry import Point
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> rows = cols = 40
                >>> arr = np.stack([
                ...     np.full((rows, cols), 10.0), np.full((rows, cols), 10.0),
                ...     np.zeros((rows, cols)), np.zeros((rows, cols)),
                ... ])
                >>> flow = Dataset.from_array(
                ...     arr=arr,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 40000.0), cell_size=1000.0, epsg=32633
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> seed = GeoDataFrame(geometry=[Point(38000.0, 20000.0)], crs="EPSG:32633")
                >>> paths = flow.vector.trace_particles(
                ...     u_bands=[0, 1], v_bands=[2, 3], times=[-3600.0, 0.0],
                ...     seeds=seed, duration=-3600.0,
                ... )
                >>> coords = paths.geometry.iloc[0].coords
                >>> round(coords[-1][0] - coords[0][0])
                -36000
                >>> list(paths["timestamps"].iloc[0])[-1]
                -3600.0

                ```

        See Also:
            - `pyramids.dataset.engines.vectorize._Vector.trace_streamlines`: the steady
              case, when one pair of bands describes the whole flow.
        """
        self._check_particle_arguments(u_bands, v_bands, times, duration, step, seeds)
        moments = np.asarray(times, dtype="float64")

        u_stack, v_stack, domain = self._read_flow_stack(u_bands, v_bands)
        transform = self._ds.geotransform
        cell_x = transform[1]
        crs = CRS.from_user_input(self._ds.crs)
        geographic = crs.is_geographic
        semi_major, eccentricity_squared, metres_per_cell_unit = self._crs_scaling(
            crs, geographic, transform, domain
        )
        span = float(abs(cell_x)) * self._ds.columns
        # "Spans the globe" is measured in CELLS, not in a fixed number of degrees. An
        # absolute threshold forgave more ground as the grid got finer -- one cell at
        # 1 degree, four at 0.25, a hundred at 0.01 -- and a grid a full degree short of
        # global still wrapped, so the stencil read columns `(cols-1, 0)` a degree of real
        # longitude apart as adjacent and reported a velocity for ground the raster does
        # not cover. Half a cell is the tolerance: a grid is global when its east edge
        # meets its west edge to within the resolution it is stored at.
        closes_the_globe = abs(span - 360.0) <= 0.5 * abs(cell_x)
        wrapping = (geographic and closes_the_globe) if wrap is None else bool(wrap)
        # Scaled by the MAGNITUDE being compared, not only the span. `_integrate_paths`
        # accumulates `moment = moment + seconds_per_step`, whose rounding grows with
        # `moment` itself, so a CF epoch origin (`seconds since 1970-01-01`, which this
        # repo's own fixtures carry) drifted 8.6e-4 s against a span-only allowance of
        # 3.6e-6 s and `reach` refused the whole final step.
        covered_tolerance = 1e-9 * max(
            1.0,
            abs(float(moments[0])),
            abs(float(moments[-1])),
            float(moments[-1] - moments[0]),
        )

        def velocity(x_pos: np.ndarray, y_pos: np.ndarray, moment: float):
            """Ground velocity in CRS units per second at a position and a moment."""
            # A path is entitled to reach the final moment exactly. The last stage lands
            # on `times[-1]` and accumulated float error puts it a few ulps beyond, which
            # a bare `<=` refuses -- costing the whole last step. The tolerance is scaled
            # to the covered span so it stays a rounding allowance, not a real extension.
            reach = (
                moments[0] - covered_tolerance
                <= moment
                <= moments[-1] + covered_tolerance
            )
            if wrapping:
                x_pos = _wrap_longitude(x_pos, transform, self._ds.columns)
            cols_f, rows_f = _world_to_fractional_cell(transform, x_pos, y_pos)
            # Sample the two bracketing steps at the parcels, THEN blend -- not blend the
            # whole grid and then sample. Both operations are linear, so the two orders
            # agree exactly, but this one costs O(parcels) per stage instead of O(cells):
            # on a 400x400 grid the grid-first order took 12.88 s against 0.49 s for the
            # steady tracer, for a single parcel.
            lower, upper, weight = _time_bracket(moments, moment)
            east_low, north_low, usable = _sample_bilinear(
                (u_stack[lower], v_stack[lower]), domain, rows_f, cols_f, wrap=wrapping
            )
            if upper == lower:
                east, north = east_low, north_low
            else:
                east_high, north_high, _ = _sample_bilinear(
                    (u_stack[upper], v_stack[upper]),
                    domain,
                    rows_f,
                    cols_f,
                    wrap=wrapping,
                )
                east = (1.0 - weight) * east_low + weight * east_high
                north = (1.0 - weight) * north_low + weight * north_high
            if geographic:
                per_lon, per_lat = _metres_per_degree(
                    y_pos, semi_major, eccentricity_squared
                )
                per_lon = np.where(np.abs(per_lon) < 1e-6, np.inf, per_lon)
                moved = (east / per_lon, north / per_lat)
            else:
                moved = (east / metres_per_cell_unit, north / metres_per_cell_unit)
            return moved[0], moved[1], usable & reach

        seconds_per_step = self._particle_step(
            step, duration, u_stack, v_stack, domain, transform, metres_per_cell_unit
        )
        count = max(1, int(np.ceil(abs(duration) / seconds_per_step)))
        if count > _MAX_STEPS:
            if step is not None:
                raise ValueError(
                    f"step={step!r} over duration={duration!r} would need {count} steps, "
                    f"more than the {_MAX_STEPS} this method integrates; pass a larger step."
                )
            count = _MAX_STEPS
        signed_step = duration / count

        x_pos, y_pos = self._place_seeds(seeds, domain, transform, rng)
        # Forwards starts at the first moment the flow describes; backwards starts at the
        # last and walks down through it. Starting a backward trace at `times[0]` would
        # step straight off the front of the covered span and return nothing at all.
        start_time = float(moments[0] if duration > 0 else moments[-1])
        track_x, track_y, vertices = _integrate_paths(
            velocity, x_pos, y_pos, count, signed_step, start_time=start_time
        )
        # The output is NOT folded. Folding every vertex into the grid's own longitude
        # window put 179.99 next to -179.52 either side of the seam, and joining those in
        # order drew one segment 359.5 degrees the wrong way round the world: the geometry
        # measured 390 degrees against a real 31, and `is_simple` was False. A crossing
        # path keeps counting instead, so the line is the trajectory it claims to be. The
        # fold stays inside `velocity`, which is where it is needed -- to read the field
        # at a longitude past the east edge.
        lines, stamps = _paths_to_geometry(track_x, track_y, vertices, signed_step)
        traced = FeatureCollection(
            GeoDataFrame({"timestamps": stamps}, geometry=lines, crs=crs)
        )
        return traced

    def trace_streamlines(
        self,
        u_band: int = 0,
        v_band: int = 1,
        *,
        seeds: int | FeatureCollection | GeoDataFrame = 200,
        duration: float,
        step: float | None = None,
        rng: int | None = None,
    ) -> FeatureCollection:
        """Trace the path a parcel takes through a steady vector field.

        The vector counterpart of `contour`: where `contour` walks one band and emits
        iso-value lines, this follows the flow of a u/v band pair and emits the
        trajectories themselves, as lines a caller can animate or measure. The field is
        read as steady -- every parcel sees the same components however long it travels.

        Each step is fourth-order Runge-Kutta over bilinearly interpolated components, so
        a closed orbit stays closed; a first-order step would spiral out of one. A path
        ends where its interpolation stencil reaches a gap -- a no-data cell, a NaN or an
        infinity -- or the centre of an outermost cell, which is where the 2x2 stencil runs
        out: on a 1000 m grid spanning x to 20000 the last vertex lands at 19500, half a
        cell short of the extent. A path keeps the vertices it already had; one left with fewer than two vertices is
        dropped.

        On a **geographic** CRS the components are converted to degrees at each parcel's
        own latitude, on the CRS's ellipsoid. On a **projected** CRS they are applied in
        the CRS's own grid units, converted only by the axis unit factor -- the
        projection's point scale factor is *not* applied. For a conformal projection the
        two differ: at 60 degrees north the local scale is 0.9997 on EPSG:32633 (a 0.03 %
        error) but 1.9950 on EPSG:3857, where a path therefore covers about half the
        ground distance the same components would cover on the ellipsoid. Reproject to an
        equidistant or local CRS when ground distance is what matters.

        Args:
            u_band: The eastward component, in metres per second -- read as grid units per
                second on a projected CRS, see above.
            v_band: The northward component, in metres per second, on the same terms.
            seeds: Where paths start: a point `FeatureCollection` / `GeoDataFrame`, or how
                many to place at random on cells that hold data, capped at the number of
                such cells (a `numpy` integer counts).
                A frame's own declared CRS is adopted and reprojected into the raster's, the
                rule `sample` follows; a frame declaring no CRS is read as-is, in the
                raster's.
            duration: How long to follow each parcel, in seconds.
            step: Seconds between vertices. `None` moves the fastest parcel about half a
                cell -- half of the SHORTER of the two cell extents, so the step is safe on
                an anisotropic grid rather than only in x. The actual step is `duration`
                divided by a whole number of steps, so a path that runs the whole way lands
                its last vertex on `duration` exactly; one cut short by a gap or by running
                out of stencil ends at the time it stopped. No call integrates more than
                20,000 steps (`_MAX_STEPS`): a step this method chose is coarsened to that
                ceiling, while one the caller named is refused, since silently coarsening it
                would make `timestamps` disagree with the request.
            rng: Seed for the random starts, so a call can be repeated.

        Returns:
            FeatureCollection: One `LineString` per path in the dataset's CRS, with a
            `timestamps` column holding, per row, the seconds since that path started --
            one value per vertex. That is the column name and shape `WebMap.trips()`
            reads, so the result animates as it is.

        Raises:
            ValueError: If `duration` or `step` is not positive, if `seeds` is a count
                that is not positive, if `seeds` is a frame holding no point geometry, if
                `u_band` or `v_band` is outside the dataset's bands, if the dataset has no
                CRS to measure a parcel's travel in, if the u/v pair is no-data everywhere,
                if the raster is smaller than 2x2 (bilinear interpolation needs that
                stencil), or if an explicit `step` would need more than 20,000 steps to
                cover `duration`.
                `GeoTransform.invert` raises the same type, with
                `geotransform (...) is not invertible.`, if the dataset's geotransform
                has a zero determinant.

        Examples:
            - Trace a uniform eastward field and read how far a parcel got:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.stack([np.full((20, 20), 10.0), np.zeros((20, 20))])
                >>> ds = Dataset.from_array(
                ...     arr=arr,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 20000.0), cell_size=1000.0, epsg=32633
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> paths = ds.vector.trace_streamlines(seeds=4, duration=600.0, rng=0)
                >>> paths.geometry.geom_type.unique().tolist()
                ['LineString']
                >>> max(round(path.length) for path in paths.geometry)
                6000

                ```
            - Every vertex carries its own elapsed time, starting at zero:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.stack([np.full((20, 20), 5.0), np.full((20, 20), 5.0)])
                >>> ds = Dataset.from_array(
                ...     arr=arr,
                ...     geo_ref=GeoReference(
                ...         top_left_corner=(0.0, 20000.0), cell_size=1000.0, epsg=32633
                ...     ),
                ...     no_data_value=-9999.0,
                ... )
                >>> paths = ds.vector.trace_streamlines(seeds=1, duration=400.0, rng=0)
                >>> times = list(paths["timestamps"].iloc[0])
                >>> times[0], times[-1]
                (0.0, 400.0)
                >>> len(times) == len(paths.geometry.iloc[0].coords)
                True

                ```

        See Also:
            - `pyramids.dataset.engines.vectorize._Vector.contour`: iso-value lines from a
              single band, the scalar counterpart of this method.
            - `pyramids.dataset.engines.analysis._Analysis.plot_vector_field`: draws the
              same `u_band`/`v_band` pair as arrows or matplotlib streamlines.
        """
        self._check_trace_arguments(duration, step, seeds, u_band, v_band)
        # The mask has to be judged where the sentinel lives. `read_array` answers in
        # physical units (#1124) while `no_data_value` is a stored value, so comparing the
        # two matches nothing on a packed band: a `-9999` sentinel at `scale=0.01` reads
        # back as `-99.99`, every gap is promoted to a real measurement, and the sentinel's
        # physical magnitude then sets the default step. `_domain_read` already solves
        # this -- reuse it rather than repeat it.
        u_raw, u_domain = self._ds.analysis._domain_read(u_band)
        v_raw, v_domain = self._ds.analysis._domain_read(v_band)
        u_arr = np.asarray(u_raw).astype("float64")
        v_arr = np.asarray(v_raw).astype("float64")
        # A non-NaN sentinel is compared with `np.isclose`, which never matches NaN, so a
        # band's NaN cells stay inside the domain and poison the arithmetic -- NaN reaches
        # `fastest`, and `int(np.ceil(duration / nan))` raises an error naming nothing the
        # caller can act on. The histogram (analysis.py:6302) and `to_image` (:6667) add
        # the same term for the same reason. `isfinite` rather than `~isnan` because an
        # `inf` cell is neither the sentinel nor NaN: it used to survive into `fastest`,
        # make the requested step 0.0 and divide by zero. `_sample_bilinear` already drew
        # this distinction for positions. Unconditional because the two reads above are
        # cast to float64 whatever the band's storage type, so an integer band simply
        # yields an all-True term here.
        domain = u_domain & v_domain & np.isfinite(u_arr) & np.isfinite(v_arr)
        if not domain.any():
            raise ValueError(
                "every cell of the u/v pair is no-data; there is nothing to trace."
            )

        transform = self._ds.geotransform
        _, cell_x, row_rotation, _, col_rotation, cell_y = transform
        crs = CRS.from_user_input(self._ds.crs)
        geographic = crs.is_geographic
        semi_major, eccentricity_squared, metres_per_cell_unit = self._crs_scaling(
            crs, geographic, transform, domain
        )

        def velocity(x_pos: np.ndarray, y_pos: np.ndarray, moment: float):
            """Ground velocity in CRS units per second, and where it could be read.

            A closure rather than a module function so it keeps the field, the domain and
            the CRS scaling without threading eight arguments through every RK4 stage.

            `moment` is accepted and ignored: this field is steady, so every Runge-Kutta
            stage reads the same components and the integrator's time-aware scheme
            collapses to the autonomous one, bit for bit.
            """
            cols_f, rows_f = _world_to_fractional_cell(transform, x_pos, y_pos)
            east, north, usable = _sample_bilinear(
                (u_arr, v_arr), domain, rows_f, cols_f
            )
            if geographic:
                per_lon, per_lat = _metres_per_degree(
                    y_pos, semi_major, eccentricity_squared
                )
                # Guard the pole, where a degree of longitude vanishes and the eastward
                # component would become an infinite number of degrees per second.
                per_lon = np.where(np.abs(per_lon) < 1e-6, np.inf, per_lon)
                moved = (east / per_lon, north / per_lat)
            else:
                moved = (east / metres_per_cell_unit, north / metres_per_cell_unit)
            return moved[0], moved[1], usable

        if step is None:
            speed = np.hypot(u_arr, v_arr)
            fastest = float(speed[domain].max())
            # Half of the SHORTER cell extent, not of `cell_x`. `GeoTransform.cell_size`
            # reports the x term alone, and taking a physical step from it strands a
            # parcel on an anisotropic grid: on a 1000 m x 10 m raster a half-`cell_x`
            # step moves 50 rows at once and every path is dropped with one vertex. The
            # hypot form also covers a rotated grid, where a column's true width is
            # `hypot(gt[1], gt[4])` rather than `gt[1]`.
            cell_span = min(
                float(np.hypot(cell_x, col_rotation)),
                float(np.hypot(row_rotation, cell_y)),
            )
            requested = (
                duration
                if fastest <= 0.0
                else 0.5 * cell_span * metres_per_cell_unit / fastest
            )
        else:
            requested = step
        count = max(1, int(np.ceil(duration / requested)))
        if count > _MAX_STEPS:
            if step is not None:
                raise ValueError(
                    f"step={step!r} over duration={duration!r} would need {count} steps, "
                    f"more than the {_MAX_STEPS} this method integrates; pass a larger step."
                )
            # The default step came from the fastest cell in the field, which an outlier
            # can set for every parcel. Coarsen to the ceiling rather than refuse: the
            # caller asked for no particular step, so the method owes them a result.
            count = _MAX_STEPS
        # Divide the duration evenly so the final vertex lands on `duration` exactly
        # rather than overshooting it by a partial step.
        seconds_per_step = duration / count

        x_pos, y_pos = self._place_seeds(seeds, domain, transform, rng)
        track_x, track_y, vertices = _integrate_paths(
            velocity, x_pos, y_pos, count, seconds_per_step
        )
        lines, stamps = _paths_to_geometry(track_x, track_y, vertices, seconds_per_step)
        traced = FeatureCollection(
            GeoDataFrame({"timestamps": stamps}, geometry=lines, crs=crs)
        )
        return traced

    def to_geodataframe(
        self,
        *,
        bands: int | Sequence[int] | None = None,
        geometry: str = "point",
        location: str = "center",
        values: bool = True,
        dropna: bool | None = None,
        mask: GeoDataFrame | None = None,
        touch: bool = True,
        tile: bool | None = None,
        tile_size: int = 256,
        crs: Any = None,
    ) -> FeatureCollection:
        """Convert the raster to a `GeoDataFrame`, one row per cell.

        Each cell becomes a row carrying a `geometry` column — a point at the cell centre
        (or corner) or a polygon covering the cell — plus, when `values=True`, one column per
        selected band (`Band_N`, or the band's name) holding its physical value. This is the vector/GIS
        view of the raster; for the coordinate-keyed, invertible pandas frame use
        :meth:`pyramids.dataset.engines.io._IO.to_dataframe`. Values are physical, as `read_array` returns them: a
        CF-packed band (`scale_factor` / `add_offset`) is unpacked, and a cell holding band 0's
        no-data sentinel is dropped, matched in those physical units, identically on the tiled
        and whole-array paths.

        Args:
            bands: Which band value columns to attach, 0-based — `None` (default) every band,
                an `int` one band, or a sequence the listed bands (like `to_dataframe` and
                `to_xyz`). Honoured only when `values=True`; the rows stay band 0's domain
                regardless (the geometry and the no-data drop are keyed on band 0), so a subset
                that omits band 0 still returns band 0's cells, each carrying only the requested
                band columns. Combining `bands=` with `values=False` is refused.
            geometry: The cell geometry, `"point"` (default) or `"polygon"` (case-insensitive).
            location: For `geometry="point"`, the point position — `"center"` (default) or
                `"corner"` (the cell's top-left corner). Ignored for polygons.
            values: Whether to attach the band values. `True` (default) adds one column per band
                (physical units; a gap is dropped). `False` returns a geometry-only frame
                (`geometry` + `id`) — the cell footprints alone.
            dropna: Whether to drop no-data cells. `None` (default) drops them when `values=True`
                (a value table cannot carry a gap); when `values=False` it keeps every cell,
                except that a `mask` then selects the touched cells (so the geometry-only and
                values paths return the same cells). For the geometry-only case (`values=False`)
                pass `True`/`False` to force it;
                `values=True` with an explicit `dropna=False` is refused (the value table
                always drops gaps).
            mask: A `GeoDataFrame` to crop to before converting — honoured on both the values
                and the geometry-only path. Cells are selected by `touch`.
            touch: With `mask`, take every cell the mask overlaps (`True`, the default), or only
                those whose centre it holds. A grid with 2-D coordinates is always taken by the
                centres.
            tile: Read the raster in tiles rather than in one pass, bounding peak memory on a
                large raster (with `values=True`). `None` (default) auto-selects by array size;
                the rows are identical either way. Ignored when `values=False`.
            tile_size: Tile size in cells per axis (with `tile`). Default 256.
            crs: Relabel the result's CRS — this only changes the label, it does **not**
                reproject the coordinates (use `to_crs` for that), and it warns if it overrides
                a raster that already carries a different CRS. `None` (default) keeps the
                raster's own CRS.

        Returns:
            FeatureCollection: One row per cell — a `geometry` column, plus one `Band_N` value
            column per selected band (`values=True`) or an `id` column (`values=False`), in
            north-up row-major order. A `FeatureCollection` is a `geopandas.GeoDataFrame` subclass, so it is
            usable as one and also carries pyramids' GIS methods (`to_file`, `to_crs`, …).

        Raises:
            ValueError: `geometry` is neither `"point"` nor `"polygon"`; `location` is neither
                `"center"` nor `"corner"`; `values=True` was combined with an explicit
                `dropna=False`; `bands=` was combined with `values=False`; or a `bands=` index
                is empty, out of range, or duplicated.
            TypeError: `bands=` is a `bool` or a `str` (see
                :func:`~pyramids.base._band_layout.normalize_band_selection`).

        Examples:
            - Cell centres carrying their band values:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[1.0, 2.0], [3.0, 4.0]]),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ... )
                >>> gdf = ds.vector.to_geodataframe(geometry="point")
                >>> gdf["Band_1"].tolist()
                [1.0, 2.0, 3.0, 4.0]
                >>> gdf.geometry.iloc[0].wkt
                'POINT (0.5 1.5)'

                ```
            - A band subset — only the requested band's column, over band 0's cells:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]]),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> gdf = ds.vector.to_geodataframe(geometry="point", bands=[1])
                >>> list(gdf.columns)
                ['Band_2', 'geometry']
                >>> gdf["Band_2"].tolist()
                [10.0, 20.0, 30.0, 40.0]

                ```
            - Geometry only — the cell polygons, no values:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> ds = Dataset.from_array(
                ...     np.array([[1.0, 2.0], [3.0, 4.0]]),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ... )
                >>> gdf = ds.vector.to_geodataframe(geometry="polygon", values=False)
                >>> list(gdf.columns)
                ['geometry', 'id']
                >>> len(gdf)
                4

                ```
            - A CF-packed band gives physical values, and its gap is dropped:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> packed = Dataset.from_array(
                ...     np.array([[100, -9999], [300, 400]], dtype="int16"),
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ...     no_data_value=-9999,
                ... )
                >>> packed.bands.scale = [0.01]
                >>> packed.vector.to_geodataframe(geometry="point")["Band_1"].tolist()
                [1.0, 3.0, 4.0]

                ```
        """
        geom = self._validate_geodataframe_args(geometry, location, values, dropna)

        if not values and bands is not None:
            raise ValueError(
                "to_geodataframe(values=False) returns geometry only, so bands= selects "
                "no columns; omit bands= or pass values=True to get the band value columns."
            )

        # Crop to the mask up front so both the geometry-only and the values path honour it:
        # a masked `values=False` call must return the AOI's cell footprints, not silently the
        # whole raster.
        if mask is not None:
            # `crop` takes a polygon by the cell centres whatever `touch` says, so the cells it
            # merely overlaps are asked for separately (#1974).
            touched = touch and isinstance(mask, gpd.GeoDataFrame)
            src_ds = (
                self._ds._crop_touched(mask)
                if touched
                else self._ds._crop(mask=mask, touch=touch)
            )
        else:
            src_ds = self._ds

        # Geometry-only: the cell footprints, no band values. `dropna` defaults to keeping
        # every cell (the old get_cell_points/get_cell_polygons behaviour) — but when a mask
        # was given, default to dropping the cropped-out (no-data) cells so the geometry-only
        # path returns the same mask-shaped cells the values path does, not the whole bbox.
        if not values:
            drop = (mask is not None) if dropna is None else dropna
            if geom == "point":
                gdf = src_ds.cell._cell_points(location=location, domain_only=drop)
            else:
                gdf = src_ds.cell._cell_polygons(domain_only=drop)
            if crs is not None:
                gdf = self._relabel_crs(gdf, crs, stacklevel=3)
            return FeatureCollection(gdf)

        # Bound by the band-column count actually indexed in `_values_geodataframe` below
        # (identical to band_count for a raster), so a validated index can never fall outside
        # the extract frame.
        selected = normalize_band_selection(
            bands, len(self._ds.band_names), caller="Dataset.to_geodataframe"
        )
        return self._values_geodataframe(
            src_ds, geom, location, tile, tile_size, crs, selected
        )

    @staticmethod
    def _validate_geodataframe_args(
        geometry: str, location: str, values: bool, dropna: bool | None
    ) -> str:
        """Validate the `to_geodataframe` arguments, returning the lower-cased geometry."""
        geom = geometry.lower()
        if geom not in ("point", "polygon"):
            raise ValueError(
                f"to_geodataframe() got geometry={geometry!r}; expected 'point' or 'polygon'."
            )
        if values and dropna is not None and not dropna:
            raise ValueError(
                "to_geodataframe(values=True) always drops no-data cells (a value row cannot "
                "carry a gap); pass values=False to keep every cell's geometry, or omit dropna."
            )
        if location not in ("center", "corner"):
            raise ValueError(
                f"to_geodataframe() got location={location!r}; expected 'center' or 'corner'."
            )
        return geom

    def _values_geodataframe(
        self,
        src_ds,
        geom: str,
        location: str,
        tile: bool | None,
        tile_size: int,
        crs: Any,
        selected: list[int],
    ) -> FeatureCollection:
        """Build the `Band_N` value table + cell geometry — the `values=True` path.

        `selected` is the 0-based band subset from `bands=`. The read and the no-data drop
        still run over band 0 (the geometry and the drop are keyed on band 0, so the rows are
        band 0's domain), and only the surviving value columns are narrowed to `selected`
        before the geometry is attached — a subset that omits band 0 still returns band 0's
        cells, each carrying only the requested band columns.
        """
        band_names = src_ds.band_names

        # None auto-selects on the array's byte size: keep the fast whole-array read for
        # everyday rasters, tile a large one so the full-band ndarray is never allocated
        # (#969). The tiled path is byte-identical (same row-major rows), so this only trades
        # memory for throughput. Sum the per-band itemsizes so a mixed-dtype stack is
        # estimated correctly.
        if tile is None:
            bytes_per_cell = sum(np.dtype(dt).itemsize for dt in src_ds.dtype)
            full_bytes = src_ds.rows * src_ds.columns * bytes_per_cell
            tile = full_bytes > _AUTO_TILE_BYTES

        # Both branches read `src_ds` -- the cropped dataset when a mask was given -- so the
        # values and the geometry attached below come from the same extent.
        if tile:
            df = src_ds.vector._extract_values_tiled(band_names, tile_size)
        else:
            df = src_ds.vector._extract_values_full(band_names)

        df = df.drop(columns=["burn_value", "geometry"], errors="ignore")
        # The extract methods return exactly one column per band, in band order, so a 0-based
        # band index is its column position. Enforce that invariant with a real raise (not an
        # assert, which `python -O` would strip): a future non-band column surviving into `df`
        # would otherwise make the positional narrow below silently mislabel values against the
        # geometry instead of failing.
        if df.shape[1] != len(band_names):
            raise RuntimeError(
                f"_values_geodataframe expected {len(band_names)} band columns from the "
                f"extract, got {list(df.columns)}; the bands= positional selection would "
                "mislabel values against the geometry."
            )
        # Narrow to the requested bands by position, so a band subset keeps band 0's rows but
        # only its value columns.
        df = df.iloc[:, selected]
        gdf = self._attach_geometry(src_ds, df, geom, location)
        if crs is not None:
            gdf = self._relabel_crs(gdf, crs)
        return FeatureCollection(gdf)

    def _extract_values_tiled(self, band_names: list, tile_size: int) -> pd.DataFrame:
        """Extract raster band values into a DataFrame using tiles.

        Tiles are read tile by tile, but each cell's position in the raster is
        carried alongside its values and the result is sorted by it, so the row
        order matches `_extract_values_full` exactly. Without that, rows came
        out tile-major while the geometry `_attach_geometry` builds is
        row-major, and `to_geodataframe` zips the two positionally --
        `tile=True` with `add_geometry` silently mismatched values and geometry
        on any raster spanning more than one tile.

        The tiles come from `_IO._flatten_cells` (a windowed read), in physical units,
        so the no-data rows are dropped by band 0's sentinel in those units
        (`_Analysis._physical_no_data`).

        Args:
            band_names (list): Band names for the DataFrame columns.
            tile_size (int): Tile size in pixels.

        Returns:
            pd.DataFrame: Concatenated DataFrame from all tiles, no-data rows removed.
        """
        # The sentinel in the units the tiles are in: the flattener reads physical
        # values, so the stored `-9999` matched nothing and the gap became a row.
        no_data_value = self._ds.analysis._physical_no_data(0)
        columns = self._ds.columns
        selected = list(range(len(band_names)))
        df_list = []
        for x_off, y_off, x_size, y_size in self._ds.io._tile_offsets(tile_size):
            # One tile's physical cells from the shared flattener; a window keeps the
            # full band stack from ever being allocated at once (#969).
            values, rows, cols = self._ds.io._flatten_cells(
                selected,
                unpack=True,
                window=Window(col_off=x_off, row_off=y_off, cols=x_size, rows=y_size),
            )
            df = pd.DataFrame(values, columns=band_names)
            # Each cell's index in the full raster, so the concatenated frame
            # can be restored to row-major order. Computed before the no-data
            # rows are dropped, which is what makes it survive the drop. The
            # flattener already offsets rows/cols by the window.
            df[_CELL_ORDER] = rows * columns + cols
            if no_data_value is not None:
                df[band_names] = df[band_names].replace(no_data_value, np.nan)
            # Drop on band 0 only: the geometry is built from band 0's domain
            # (`_attach_geometry` -> `_cell_points(domain_only=True)`), so dropping on any band
            # would leave fewer value rows than geometries and break the positional zip on a
            # raster whose bands have different no-data footprints. A cell valid in band 0 but
            # no-data in another band keeps its row (that band reads `NaN`).
            df = df.dropna(axis=0, subset=[band_names[0]])
            if not df.empty:
                df_list.append(df)

        if not df_list:
            return pd.DataFrame(columns=band_names)

        combined = pd.concat(df_list, ignore_index=True)
        return (
            combined.sort_values(_CELL_ORDER, kind="stable")
            .drop(columns=[_CELL_ORDER])
            .reset_index(drop=True)
        )

    def _extract_values_full(self, band_names: list) -> pd.DataFrame:
        """Extract all raster band values into a DataFrame (no tiling).

        The values come from `read_array`, in physical units, so the no-data rows are
        dropped by band 0's sentinel in those units (`_Analysis._physical_no_data`) --
        the same rule `_extract_values_tiled` applies.

        Args:
            band_names (list): Band names for the DataFrame columns.

        Returns:
            pd.DataFrame: DataFrame with one column per band, no-data rows removed.
        """
        # The shared flattener's physical `(n_cells, bands)` matrix in row-major order --
        # the same one-column-per-band layout this build expects.
        selected = list(range(self._ds.band_count))
        values, _, _ = self._ds.io._flatten_cells(selected, unpack=True)
        df = pd.DataFrame(values, columns=band_names)
        # The sentinel in the units `arr` is in. `read_array` answers physically, so on a
        # packed band the stored `-9999` appears as `-98.49` and replacing the stored
        # value dropped nothing -- every gap became a row of data.
        sentinel = self._ds.analysis._physical_no_data(0)
        if sentinel is not None:
            df.replace(sentinel, np.nan, inplace=True)
        # Drop on band 0 only so the surviving rows match the band-0 geometry (see the tiled
        # path); a per-band no-data footprint otherwise crashes the geometry zip.
        return df.dropna(axis=0, subset=[band_names[0]], ignore_index=True)

    @staticmethod
    def _relabel_crs(
        gdf: gpd.GeoDataFrame, crs: Any, stacklevel: int = 4
    ) -> gpd.GeoDataFrame:
        """Relabel a frame's CRS without reprojecting, warning on a differing override.

        `set_crs` changes the label only; if the frame already carries a *different* CRS the
        coordinates stay put and would be mislabelled, so warn — reprojection is `to_crs`.
        `stacklevel` counts the frames from here up to the user's call.
        """
        existing = gdf.crs
        if existing is not None and not existing.equals(CRS.from_user_input(crs)):
            warnings.warn(
                f"to_geodataframe(crs={crs!r}) relabels the CRS without reprojecting; the "
                f"coordinates stay in {existing.srs}. Use to_crs() to reproject.",
                stacklevel=stacklevel,
            )
        return gdf.set_crs(crs, allow_override=True)

    @staticmethod
    def _attach_geometry(
        src, df: pd.DataFrame, geometry_type: str, location: str = "center"
    ) -> gpd.GeoDataFrame:
        """Attach point or polygon geometry to a DataFrame.

        Args:
            src: The dataset to derive cell geometries from.
            df (pd.DataFrame): DataFrame with band values.
            geometry_type (str): "point" or "polygon".
            location (str): For points, "center" or "corner". Ignored for polygons.

        Returns:
            gpd.GeoDataFrame: GeoDataFrame with geometry column.
        """
        if geometry_type.lower() == "point":
            coords = src.cell._cell_points(location=location, domain_only=True)
        else:
            coords = src.cell._cell_polygons(domain_only=True)

        gdf = gpd.GeoDataFrame(df.loc[:], geometry=coords["geometry"].to_list())
        # Carry the CRS object across rather than reducing it to an EPSG int:
        # `to_epsg()` is None for a CRS the register does not name, and a code
        # only GDAL's PROJ database carries fails when geopandas looks it back up
        # through pyproj (issue #943). The object needs no lookup at all.
        gdf = gdf.set_crs(coords.crs)
        return gdf

    def translate(self, path: str | Path | None = None, **kwargs: Any) -> Dataset:
        """Convert, subset, resample, or rescale the raster via `gdal.Translate`.

        The translate function can be used to
        - Convert Between Formats: Convert a raster from one format to another (e.g., from GeoTIFF to JPEG).
        - Subset: Extract a subregion of a raster.
        - Resample: Change the resolution of a raster.
        - Reproject: Change the coordinate reference system of a raster.
        - Scale Values: Scale pixel values to a new range.
        - Change Data Type: Convert the data type of the raster.
        - Apply Compression: Apply compression to the output raster.
        - Apply No-Data Values: Define no-data values for the output raster.

        Args:
            path (str | Path | None):
                Destination for the output. `None` (default) keeps the result in memory (the `MEM`
                driver). Otherwise the extension alone selects the output driver (`.tif` -> GTiff,
                `.png` -> PNG, `.jpg` -> JPEG, `.nc` -> netCDF, …), which is what makes the format
                conversion listed above reachable. `gdal.Translate` writes by copy, so a
                write-by-copy-only format such as PNG or JPEG is accepted here even though the
                `Create`-based constructors (`Dataset.from_array`, `Dataset.create_empty`) refuse it.
            **kwargs:
                Options forwarded to :func:`gdal.TranslateOptions`:
                unscale:
                    unscale values with scale and offset metadata.
                scaleParams:
                    list of scale parameters, each of the form [src_min,src_max] or [src_min,src_max,dst_min,dst_max]
                outputType:
                    output type (gdalconst.GDT_Byte, etc...)
                exponents:
                    list of exponentiation parameters
                bandList:
                    array of band numbers (index start at 1)
                maskBand:
                    mask band to generate or not ("none", "auto", "mask", 1, ...)
                creationOptions:
                    list or dict of creation options
                srcWin:
                    subwindow in pixels to extract: [left_x, top_y, width, height]
                projWin:
                    subwindow in projected coordinates to extract: [ulx, uly, lrx, lry]
                projWinSRS:
                    SRS in which projWin is expressed
                outputBounds:
                    assigned output bounds: [ulx, uly, lrx, lry]
                outputGeotransform:
                    assigned geotransform matrix (array of 6 values) (mutually exclusive with outputBounds)
                metadataOptions:
                    list or dict of metadata options
                outputSRS:
                    assigned output SRS
                noData:
                    nodata value (or "none" to unset it)
                rgbExpand:
                    Color palette expansion mode: "gray", "rgb", "rgba"
                xmp:
                    whether to copy XMP metadata
                resampleAlg:
                    resampling mode
                overviewLevel:
                    To specify which overview level of source files must be used
                domainMetadataOptions:
                    list or dict of domain-specific metadata options

        Returns:
            Dataset:
                The translated dataset (in memory when `path` is None).

        Raises:
            DriverNotExistError: `path` has no extension, or one the driver catalog does not know.

        Examples:
        Scale & offset:
            - the translate function can be used to get rid of the scale and offset that are used to manipulate the
            dataset, to get the real values of the dataset. `read_array` already returns those real values by
            default; `translate(unscale=True)` bakes them into a new dataset that stores them and declares no
            scale or offset.

            Scale:
                - First we will create a dataset from a float32 array with values between 1 and 10, and then we will
                    assign a scale of 0.1 to the dataset.

                    >>> import numpy as np
                    >>> from pyramids.dataset import Dataset, GeoReference
                    >>> arr = np.random.randint(1, 10, size=(5, 5)).astype(np.float32)
                    >>> print(arr) # doctest: +SKIP
                    [[5. 5. 3. 4. 2.]
                     [2. 5. 5. 8. 5.]
                     [7. 5. 6. 1. 2.]
                     [6. 8. 1. 5. 8.]
                     [2. 5. 2. 2. 9.]]
                    >>> top_left_corner = (0, 0)
                    >>> cell_size = 0.05
                    >>> dataset = Dataset.from_array(
                    ...     arr,
                    ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
                    ... )
                    >>> print(dataset)  # doctest: +SKIP
                    <BLANKLINE>
                                Top Left Corner: (0.0, 0.0)
                                Cell size: 0.05
                                Dimension: 5 * 5
                                EPSG: 4326
                                Number of Bands: 1
                                Band names: ['Band_1']
                                Band colors: {0: 'undefined'}
                                Band units: ['']
                                Scale: [1.0]
                                Offset: [0]
                                Mask: -9999.0
                                Data type: float32
                                File: ...
                    <BLANKLINE>
                    >>> dataset.bands.scale = [0.1]

                - now lets unscale the dataset values.

                    >>> unscaled_dataset = dataset.vector.translate(unscale=True)
                    >>> print(unscaled_dataset) # doctest: +SKIP
                    <BLANKLINE>
                                Top Left Corner: (0.0, 0.0)
                                Cell size: 0.05
                                Dimension: 5 * 5
                                EPSG: 4326
                                Number of Bands: 1
                                Band names: ['Band_1']
                                Band colors: {0: 'undefined'}
                                Band units: ['']
                                Scale: [1.0]
                                Offset: [0]
                                Mask: -9999.0
                                Data type: float32
                                File:
                    <BLANKLINE>
                    >>> print(unscaled_dataset.io.read_array()) # doctest: +SKIP
                    [[0.5 0.5 0.3 0.4 0.2]
                     [0.2 0.5 0.5 0.8 0.5]
                     [0.7 0.5 0.6 0.1 0.2]
                     [0.6 0.8 0.1 0.5 0.8]
                     [0.2 0.5 0.2 0.2 0.9]]

            offset:
                - You can also unshift the values of the dataset if the dataset has an offset: `translate(unscale=True)`
                    adds the offset to every stored value, which is what `read_array` already returns by default
                    (`read_array(unpack=False)` gives the stored values). we will create a dataset from the same array
                    we created above (values are between 1, and 10) with an offset of 100.

                    >>> dataset = Dataset.from_array(
                    ...     arr,
                    ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
                    ... )
                    >>> print(dataset)  # doctest: +SKIP
                    <BLANKLINE>
                                Top Left Corner: (0.0, 0.0)
                                Cell size: 0.05
                                Dimension: 5 * 5
                                EPSG: 4326
                                Number of Bands: 1
                                Band names: ['Band_1']
                                Band colors: {0: 'undefined'}
                                Band units: ['']
                                Scale: [1.0]
                                Offset: [0]
                                Mask: -9999.0
                                Data type: float32
                                File: ...
                    <BLANKLINE>

                - set the offset to 100.

                    >>> dataset.bands.offset = [100]

                - check if the offset has been set.

                    >>> print(dataset.bands.offset)
                    [100.0]

                - now lets unscale the dataset values.

                    >>> unscaled_dataset = dataset.vector.translate(unscale=True)
                    >>> print(unscaled_dataset.io.read_array()) # doctest: +SKIP
                    [[105. 105. 103. 104. 102.]
                     [102. 105. 105. 108. 105.]
                     [107. 105. 106. 101. 102.]
                     [106. 108. 101. 105. 108.]
                     [102. 105. 102. 102. 109.]]

                - as you see, all the values have been shifted by 100. now if you check the offset of the dataset

                    >>> print(unscaled_dataset.bands.offset)
                    [0]

            Offset and Scale together:
                - we can unscale and get rid of the offset at the same time.

                    >>> dataset = Dataset.from_array(
                    ...     arr,
                    ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
                    ... )

                - set the offset to 100, and a scale of 0.1.

                    >>> dataset.bands.offset = [100]
                    >>> dataset.bands.scale = [0.1]

                - check if the offset has been set.

                    >>> print(dataset.bands.offset)
                    [100.0]
                    >>> print(dataset.bands.scale)
                    [0.1]

                - now lets unscale the dataset values.

                    >>> unscaled_dataset = dataset.vector.translate(unscale=True)
                    >>> print(unscaled_dataset.io.read_array()) # doctest: +SKIP
                    [[100.5 100.5 100.3 100.4 100.2]
                     [100.2 100.5 100.5 100.8 100.5]
                     [100.7 100.5 100.6 100.1 100.2]
                     [100.6 100.8 100.1 100.5 100.8]
                     [100.2 100.5 100.2 100.2 100.9]]

                - Now you can see that the values were multiplied first by the scale; then the offset value was added.
                    `value * scale + offset`

                    >>> print(unscaled_dataset.bands.offset)
                    [0]
                    >>> print(unscaled_dataset.bands.scale)
                    [1.0]

        Scale between two values:
            - you can scale the values of the dataset between two values, for example, you can scale the values
                between two values 0 and 1.

                >>> dataset = Dataset.from_array(
                ...     arr,
                ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
                ... )
                >>> print(dataset.analysis.stats()) # doctest: +SKIP
                        min  max  mean      std
                Band_1  1.0  9.0   4.0  2.19089
                >>> scaled_dataset = dataset.vector.translate(scaleParams=[[1, 9, 0, 255]], outputType=gdal.GDT_Byte)
                >>> print(scaled_dataset.io.read_array()) # doctest: +SKIP
                [[128 128  64  96  32]
                 [ 32 128 128 223 128]
                 [191 128 159   0  32]
                 [159 223   0 128 223]
                 [ 32 128  32  32 255]]


        """
        if path is None:
            driver = MEMORY_DRIVER
            path = ""
        else:
            # Resolve from the extension. Forcing "GTiff" is precisely what
            # disables GDAL's own inference, so the format conversion this
            # method's docstring advertises ("from GeoTIFF to JPEG") was
            # unreachable: every destination produced a GTiff, `.nc` and `.png`
            # included, with nothing to say the extension had been ignored.
            # `gdal.Translate` writes by copy, so a copy-only format is fine
            # here even though the `Create`-based constructors refuse it.
            driver = resolve_output_driver(path, for_copy=True)

        options = gdal.TranslateOptions(format=driver, **kwargs)
        dst = gdal.Translate(str(path), self._ds.raster, options=options)
        # A copy-only driver (PNG, JPEG) hands back a read-only dataset;
        # labelling it "write" bypasses the package's ReadOnlyError guard.
        access = "write" if copy_yields_writable(driver) else "read_only"
        result = self._ds.__class__(dst, access=access)
        return result

    @staticmethod
    def _nearest_neighbour(
        array: np.ndarray, no_data_value: float | int, rows: list, cols: list
    ) -> np.typing.NDArray:
        """Fill specified cells with the value of the nearest neighbor.

            - The _nearest_neighbour method fills the cells with the given indices in rows and cols with the value
                of the nearest neighbor.
            - The raster grid is square, so the 4 perpendicular directions are of the same proximity; the function
                gives priority to the right, left, bottom, and then top, and similarly for 45-degree directions:
                right-bottom, left-bottom, left-top, right-top.

        Args:
            array (np.ndarray):
                Array to fill some of its cells with the nearest value.
            no_data_value (float | int):
                Value stored in cells that are out of the domain. Matched with
                `is_no_data`, so a NaN sentinel is recognised and a numeric one
                is matched within the package's default relative tolerance
                rather than exactly -- a neighbour within 0.1% of the sentinel
                counts as no-data and is skipped.
            rows (list[int]):
                Row indices of the cells you want to fill with the nearest neighbor.
            cols (list[int]):
                Column indices of the cells you want to fill with the nearest neighbor.

        Returns:
            np.ndarray:
                Cells of given indices filled with the value of the nearest neighbor.

        Examples:
            - Fill a single no-data hole from its right-hand neighbour (the first
              direction the algorithm tries):

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset.engines.vectorize import _Vector
              >>> arr = np.array([[1.0, 2.0, 3.0], [4.0, -9999.0, 6.0], [7.0, 8.0, 9.0]])
              >>> filled = _Vector._nearest_neighbour(arr, -9999.0, [1], [1])
              >>> float(filled[1, 1])
              6.0

              ```
        """
        if not isinstance(array, np.ndarray):
            raise TypeError(
                "src should be read using gdal (gdal dataset please read it using gdal library) "
            )
        if not isinstance(rows, list):
            raise TypeError("The `rows` input has to be of type list")
        if not isinstance(cols, list):
            raise TypeError("The `cols` input has to be of type list")

        no_rows = np.shape(array)[0]
        no_cols = np.shape(array)[1]

        # Bounds are checked *before* the array is indexed, and "a neighbour
        # exists" is kept separate from "a neighbour holds data". The previous
        # chain did neither: it gated the whole fallback sequence on whether a
        # right-hand neighbour existed (so an interior cell whose right
        # neighbour was itself no-data was never filled from any other
        # direction), and every branch indexed the array before its guard --
        # reading `col - 1` at column 0 wrapped silently to the last column,
        # and `row + 1` on the last row raised IndexError. The comparisons were
        # off by one too (`> 0` / `<= n` rather than `>= 0` / `< n`).
        for i in range(len(rows)):
            row, col = rows[i], cols[i]
            for delta_row, delta_col in _NEIGHBOUR_OFFSETS:
                neighbour_row, neighbour_col = row + delta_row, col + delta_col
                if not (0 <= neighbour_row < no_rows and 0 <= neighbour_col < no_cols):
                    continue
                neighbour = array[neighbour_row, neighbour_col]
                if not is_no_data(neighbour, no_data_value):
                    array[row, col] = neighbour
                    break
            else:
                logger.warning("the cell is isolated (No surrounding cells exist)")
        return array

    @staticmethod
    def _group_neighbours(
        array, i, j, lower_bound, upper_bound, position, values, count, cluster
    ) -> None:
        """Group neighboring cells with the same values using iterative BFS.

        Uses a queue-based breadth-first search instead of recursion to avoid
        hitting Python's recursion limit on large connected regions.

        Note: The starting cell (i, j) is enqueued but not marked. When a
        discovered neighbor later checks its own neighbors, it will find (i, j)
        still unmarked and add it to position/values. Therefore the starting
        cell appears in the output whenever it has at least one in-bound
        neighbor. The caller (cluster) handles truly isolated cells separately.
        """
        rows, cols = array.shape
        # 8-connected neighbour offsets, in the row-major order of the original
        # (-1, 0, 1) x (-1, 0, 1) double loop (minus the (0, 0) self-cell).
        offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
        queue: collections.deque[tuple[int, int]] = collections.deque()
        queue.append((i, j))

        while queue:
            ci, cj = queue.popleft()
            for di, dj in offsets:
                ni, nj = ci + di, cj + dj
                if (
                    0 <= ni < rows
                    and 0 <= nj < cols
                    and cluster[ni, nj] == 0
                    and lower_bound <= array[ni, nj] <= upper_bound
                ):
                    cluster[ni, nj] = count
                    position.append([ni, nj])
                    values.append(array[ni, nj])
                    queue.append((ni, nj))

    def cluster(
        self, lower_bound: Any, upper_bound: Any
    ) -> tuple[np.typing.NDArray, int, list, list]:
        """Group all the connected values between two bounds.

        This is connected-component **region grouping** — a flood-fill of the cells whose value falls
        within ``[lower_bound, upper_bound]`` — **not** unsupervised pixel k-means: there are no
        ``n_clusters`` / ``bands`` / ``seed`` parameters, and the output is a label raster of the
        contiguous regions, not cluster centroids. For pixel-wise k-means classification, run
        ``sklearn.cluster.KMeans`` over :meth:`read_array` and wrap the labels with :meth:`dataset_like`.

        Args:
            lower_bound (Number):
                Lower bound of the cluster.
            upper_bound (Number):
                Upper bound of the cluster.

        Returns:
            tuple[np.ndarray, int, list, list]:
                - cluster (np.ndarray):
                    Array with integers representing the cluster number per cell.
                - count (int):
                    Number of clusters in the array.
                - position (list[list[int, int]]):
                    List of [row, col] indices for the position of each value.
                - values (list[Number]):
                    Values stored in each cell in the cluster.

        Examples:
            - First, we will create a dataset with 10 rows and 10 columns.

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> np.random.seed(10)
              >>> arr = np.random.randint(1, 5, size=(5, 5))
              >>> print(arr) # doctest: +SKIP
              [[2 3 3 2 3]
               [3 4 1 1 1]
               [1 3 3 2 2]
               [4 1 1 3 2]
               [2 4 2 3 2]]
              >>> top_left_corner = (0, 0)
              >>> cell_size = 0.05
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
              ... )
              >>> from pyramids.plot import ColorScaling, CellValues  # doctest: +SKIP
              >>> dataset.plot(  # doctest: +SKIP
              ...     color=ColorScaling.boundary(bounds=[1, 1.9, 4.1, 5]),
              ...     cells=CellValues(show=True, size=12, background_threshold=5),
              ... )

              ```
              ![cluster](./../../_images/dataset/cluster.png)

            - Now let's cluster the values in the dataset that are between 2 and 4.

              ```python
              >>> lower_value = 2
              >>> upper_value = 4
              >>> cluster_array, count, position, values = dataset.vector.cluster(lower_value, upper_value)

              ```
            - The first returned output is a binary array with 1 indicating that the cell value is inside the
                cluster, and 0 is outside.

              ```python
              >>> print(cluster_array)  # doctest: +SKIP
              [[1. 1. 1. 1. 1.]
               [1. 1. 0. 0. 0.]
               [0. 1. 1. 1. 1.]
               [1. 0. 0. 1. 1.]
               [1. 1. 1. 1. 1.]]

              ```
            - The second returned value is the number of connected clusters.

              ```python
              >>> print(count) # doctest: +SKIP
              2

              ```
            - The third returned value is the indices of the cells that belong to the cluster.

              ```python
              >>> print(position) # doctest: +SKIP
              [[1, 0], [2, 1], [2, 2], [3, 3], [4, 3], [4, 4], [3, 4], [2, 4], [2, 3], [4, 2], [4, 1], [3, 0], [4, 0], [1, 1], [0, 2], [0, 3], [0, 4], [0, 1], [0, 0]]

              ```
            - The fourth returned value is a list of the values that are in the cluster (extracted from these cells).

              ```python
              >>> print(values) # doctest: +SKIP
              [3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 4, 4, 2, 4, 3, 2, 3, 3, 2]

              ```

        """
        # `squeeze=True` collapses a single-band read to the 2-D `(rows, cols)` this
        # pixel-walk indexes, not the dimension-preserving default (#1241).
        data = self._ds.io.read_array(squeeze=True)
        position: list[list[int]] = []
        values: list[Any] = []
        count = 1
        cluster = np.zeros(shape=(data.shape[0], data.shape[1]))

        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if lower_bound <= data[i, j] <= upper_bound and cluster[i, j] == 0:
                    self._group_neighbours(
                        data,
                        i,
                        j,
                        lower_bound,
                        upper_bound,
                        position,
                        values,
                        count,
                        cluster,
                    )
                    if cluster[i, j] == 0:
                        position.append([i, j])
                        values.append(data[i, j])
                        cluster[i, j] = count
                    count += 1

        return cluster, count, position, values

    def to_polygons(
        self,
        band: int | list[int] | None = None,
    ) -> GeoDataFrame:
        """Polygonize a raster band — merge connected equal-valued cells into polygons.

        - Creates vector polygons for all connected regions of pixels in the raster sharing a common
            pixel value (group neighboring cells with the same value into one polygon).

        Args:
            band (int | List[int] | None):
                Band index 0, 1, 2, 3, ...

        Returns:
            GeoDataFrame:
                GeodataFrame containing polygon geomtries for all connected regions.

        Examples:
            - First, we will create a 10*10 dataset full of random integer between 1, and 5.

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> np.random.seed(200)
              >>> arr = np.random.randint(1, 5, size=(10, 10))
              >>> print(arr)  # doctest: +SKIP
              [[3 2 1 1 3 4 1 4 2 3]
               [4 2 2 4 3 3 1 2 4 4]
               [4 2 4 2 3 4 2 1 4 3]
               [3 2 1 4 3 3 4 1 1 4]
               [1 2 4 2 2 1 3 2 3 1]
               [1 4 4 4 1 1 4 2 1 1]
               [1 3 2 3 3 4 1 3 1 3]
               [4 1 3 3 3 4 1 4 1 1]
               [2 1 3 3 4 2 2 1 3 4]
               [2 3 2 2 4 2 1 3 2 2]]
              >>> top_left_corner = (0, 0)
              >>> cell_size = 0.05
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
              ... )

              ```

            - Now, let's cluster the connected equal cells into polygons.
              ```python
              >>> gdf = dataset.vector.to_polygons()
              >>> print(gdf)  # doctest: +SKIP
                  Band_1                                           geometry
              0        3  POLYGON ((0 0, 0 -0.05, 0.05 -0.05, 0.05 0, 0 0))
              1        1  POLYGON ((0.1 0, 0.1 -0.05, 0.2 -0.05, 0.2 0, ...
              2        4  POLYGON ((0.25 0, 0.25 -0.05, 0.3 -0.05, 0.3 0...
              3        4  POLYGON ((0.35 0, 0.35 -0.05, 0.4 -0.05, 0.4 0...
              4        2  POLYGON ((0.4 0, 0.4 -0.05, 0.45 -0.05, 0.45 0...
              5        3  POLYGON ((0.45 0, 0.45 -0.05, 0.5 -0.05, 0.5 0...
              6        1  POLYGON ((0.3 0, 0.3 -0.1, 0.35 -0.1, 0.35 0, ...
              7        4  POLYGON ((0.15 -0.05, 0.15 -0.1, 0.2 -0.1, 0.2...
              8        2  POLYGON ((0.35 -0.05, 0.35 -0.1, 0.4 -0.1, 0.4...
              9        4  POLYGON ((0 -0.05, 0 -0.15, 0.05 -0.15, 0.05 -...
              10       4  POLYGON ((0.4 -0.05, 0.4 -0.15, 0.45 -0.15, 0....
              11       4  POLYGON ((0.1 -0.1, 0.1 -0.15, 0.15 -0.15, 0.1...

              ```

        """
        if band is None:
            band = 0

        names = self._ds.band_names

        def _band_name(index: int) -> str:
            # band_names can be empty (e.g. a mask dataset built internally by footprint); fall back.
            return names[index] if index < len(names) else f"Band_{index + 1}"

        if isinstance(band, int):
            gdf = self._band_to_polygon(band, _band_name(band))
        else:
            gdfs = []
            for b in band:
                gdfs.append(self._band_to_polygon(b, _band_name(b)))
            gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))

        return gdf
