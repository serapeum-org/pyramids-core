"""Interpolate scattered point samples onto a regular grid.

Backs :meth:`pyramids.dataset.Dataset.from_points` and
:meth:`pyramids.dataset.Dataset.from_point_arrays` — a GDAL-native way to turn
gauge/station observations into a continuous raster. Supports every `gdal.Grid`
algorithm (`invdist`, `invdistnn`, `nearest`, `linear`, `average`, …) via the
algorithm string.

`gdal.Grid` compares coordinates as plain numbers. For longitude and latitude that
picks the wrong nearest point, because a degree of longitude is shorter than a degree
of latitude everywhere but on the equator. So `nearest` can also search on the sphere,
which is done here with a KD-tree and not by GDAL.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from osgeo import gdal
from scipy.spatial import cKDTree

from pyramids.base._bbox import Bbox
from pyramids.base._errors import FailedToSaveError
from pyramids.base.crs import sr_from_user_input
from pyramids.feature import _ogr as _feature_ogr

if TYPE_CHECKING:  # pragma: no cover - typing only
    from geopandas import GeoDataFrame

    from pyramids.dataset.dataset import Dataset

_DEFAULT_ALGORITHM = "invdist:power=2.0:smoothing=0.0"

#: Mean radius of the earth in metres, which turns a distance on the ground into an angle.
_EARTH_RADIUS_M = 6_371_008.8

#: Pixels searched at a time. It bounds the memory of a large output: a search holds three
#: coordinates, a distance and an index for each of its pixels.
_PIXELS_PER_SEARCH = 1_000_000


def _grid_from_arrays(
    x: Any,
    y: Any,
    z: Any,
    options: Any,
) -> gdal.Dataset | None:
    """Run ``gdal.Grid`` on raw coordinate arrays, no geometry layer in between.

    ``gdal.Grid`` needs an OGR-readable source, not a NumPy array. Serialising the
    points to GeoJSON through a :class:`~geopandas.GeoDataFrame` — the path
    :func:`grid_points` falls back to for a non-point layer — pays for a shapely
    geometry per point and a verbose text encoding. Writing the three arrays to an
    in-memory CSV read through an OGR VRT skips both: the coordinates become the
    point geometry via the VRT's ``PointFromColumns`` encoding and the value rides
    along as a real field. On finite inputs the two paths produce the same grid;
    ``test_fast_path_matches_geojson_reference`` pins that equivalence.

    ``%.17g`` formats each float at the 17 significant digits that round-trip an
    IEEE-754 double exactly, so the CSV detour perturbs no coordinate. Callers pass
    only finite values here — :func:`grid_arrays` drops non-finite ones first, since
    the CSV reader would otherwise turn a NaN into a real ``0.0``.

    Args:
        x: Point x-coordinates (anything :func:`numpy.asarray` reads as 1-D).
        y: Point y-coordinates, the same length as ``x``.
        z: The value to interpolate at each point, the same length as ``x``.
        options: A :func:`osgeo.gdal.GridOptions` bundle whose ``zfield`` is
            ``"z"`` — the fixed name this helper writes the value column under.

    Returns:
        gdal.Dataset | None: The gridded raster, or ``None`` when ``gdal.Grid``
        declines the request (the caller turns that into an error).
    """
    # The OGR CSV driver names its single layer after the file stem, and an
    # OGRVRTLayer's name= is also the source layer it looks up — so the two must
    # agree or GDAL reports "Failed to find layer". Deriving both from one token
    # keeps them in step and unique across concurrent calls.
    layer = f"grid_{uuid.uuid4().hex}"
    csv_path = f"/vsimem/{layer}.csv"
    vrt_path = f"/vsimem/{layer}.vrt"
    vrt = (
        f'<OGRVRTDataSource><OGRVRTLayer name="{layer}">'
        f'<SrcDataSource relativeToVRT="0">{csv_path}</SrcDataSource>'
        "<GeometryType>wkbPoint</GeometryType>"
        '<GeometryField encoding="PointFromColumns" x="x" y="y"/>'
        '<Field name="z" src="z" type="Real"/>'
        "</OGRVRTLayer></OGRVRTDataSource>"
    )
    frame = pd.DataFrame({"x": np.asarray(x), "y": np.asarray(y), "z": np.asarray(z)})
    # Both writes live inside the try so the finally unlinks the CSV even if the VRT
    # write (or the grid) fails after it -- no /vsimem file is left behind on any
    # path. Unlink tolerates an absent file so a failure before either write is fine.
    try:
        gdal.FileFromMemBuffer(
            csv_path, frame.to_csv(index=False, float_format="%.17g").encode("utf-8")
        )
        gdal.FileFromMemBuffer(vrt_path, vrt.encode("utf-8"))
        return gdal.Grid("", vrt_path, options=options)
    finally:
        for path in (csv_path, vrt_path):
            try:
                gdal.Unlink(path)
            except RuntimeError:
                pass


def _resolve_size(
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    *,
    cell_size: float | None,
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    """Validate the output bounds and settle the output ``(width, height)``.

    Shared by both grid entry points so the degenerate-bounds guard and the
    cell-size-to-pixel arithmetic live in exactly one place.

    Args:
        minx: West edge of the output extent.
        miny: South edge.
        maxx: East edge.
        maxy: North edge.
        cell_size: Output pixel size in the coordinates' own units. Used only when
            ``width`` / ``height`` are not both given.
        width: Explicit output width in pixels, or ``None`` to derive it.
        height: Explicit output height in pixels, or ``None`` to derive it.

    Returns:
        tuple[int, int]: The ``(width, height)`` to request, each at least 1 pixel.

    Raises:
        ValueError: The bounds are empty/degenerate, neither ``cell_size`` nor both
            of ``width`` / ``height`` were given, or ``cell_size`` is not positive.
    """
    if maxx <= minx or maxy <= miny:
        raise ValueError(
            f"degenerate output bounds (minx={minx}, miny={miny}, maxx={maxx}, "
            f"maxy={maxy}); pass a valid bbox or non-collinear points."
        )
    if width is None or height is None:
        if cell_size is None:
            raise ValueError(
                "gridding requires either cell_size or both width and height."
            )
        # A non-positive cell_size otherwise slips through: a negative one clamps to
        # a 1x1 raster via max(1, round(negative)) with no error, and zero raises a
        # bare ZeroDivisionError rather than the documented ValueError.
        if cell_size <= 0:
            raise ValueError(f"cell_size must be positive, got {cell_size}.")
        width = max(1, round((maxx - minx) / cell_size))
        height = max(1, round((maxy - miny) / cell_size))
    return int(width), int(height)


def _grid_planar(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: Bbox,
    size: tuple[int, int],
    srs: str | None,
    algorithm: str,
) -> gdal.Dataset:
    """Grid the points with `gdal.Grid`, which compares coordinates as plain numbers.

    Args:
        x: Finite x-coordinates of the points.
        y: Finite y-coordinates of the points, the same length as `x`.
        z: The finite value of each point.
        bounds: `(minx, miny, maxx, maxy)` of the output.
        size: `(width, height)` of the output in pixels.
        srs: The SRS string to stamp on the output, or `None`.
        algorithm: A `gdal.Grid` algorithm string.

    Returns:
        gdal.Dataset: A single-band raster in memory.

    Raises:
        FailedToSaveError: `gdal.Grid` returned no dataset.
    """
    minx, miny, maxx, maxy = bounds
    options = gdal.GridOptions(
        format="MEM",
        algorithm=algorithm,
        zfield="z",
        outputBounds=[minx, maxy, maxx, miny],
        width=size[0],
        height=size[1],
        outputSRS=srs,
    )
    result = _grid_from_arrays(x, y, z, options)
    if result is None:
        raise FailedToSaveError(
            f"gdal.Grid returned no dataset for algorithm {algorithm!r}."
        )
    return result


def _check_metric(
    metric: str, max_distance: float | None, algorithm: str, output_srs: str | None
) -> None:
    """Refuse a `metric` or `max_distance` that the rest of the call cannot honour.

    Args:
        metric: `"planar"` or `"spherical"`.
        max_distance: The search limit in metres, or `None`.
        algorithm: The algorithm string of the call.
        output_srs: The SRS string of the call, or `None`.

    Raises:
        ValueError: `metric` is not one of the two, `max_distance` is given without the
            spherical metric or is not positive, or the spherical metric is asked for with
            another algorithm than plain `"nearest"` or without a geographic CRS.
    """
    if metric == "planar":
        if max_distance is not None:
            raise ValueError(
                "max_distance is in metres and needs metric='spherical'. A planar search is "
                "limited in the coordinates' units, with "
                "algorithm='nearest:radius1=..:radius2=..:nodata=..'."
            )
    elif metric != "spherical":
        raise ValueError(f"metric must be 'planar' or 'spherical', got {metric!r}.")
    elif algorithm.lower() != "nearest":
        raise ValueError(
            f"metric='spherical' works with algorithm='nearest' only, got {algorithm!r}. To limit "
            "the search, pass max_distance in metres and not a radius."
        )
    elif output_srs is None or not sr_from_user_input(output_srs).IsGeographic():
        raise ValueError(
            "metric='spherical' needs points in longitude and latitude, with a geographic CRS "
            "such as EPSG:4326. Name the CRS if the points have none, and reproject the points "
            "if they are in another one."
        )
    elif max_distance is not None and (np.isnan(max_distance) or max_distance <= 0):
        raise ValueError(f"max_distance must be positive, got {max_distance}.")


def _unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Points on the unit sphere, with their three coordinates on a new last axis.

    The straight line between two of them grows with the distance on the ground, so the closest
    vector is the closest point. Longitudes 360 degrees apart give the same vector.

    Args:
        lon: Longitudes in radians.
        lat: Latitudes in radians, of a shape that broadcasts with `lon`.

    Returns:
        np.ndarray: The vectors, of the broadcast shape plus an axis of 3.
    """
    x = np.cos(lat) * np.cos(lon)
    return np.stack(
        [x, np.cos(lat) * np.sin(lon), np.broadcast_to(np.sin(lat), x.shape)], -1
    )


def _grid_on_sphere(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    bounds: Bbox,
    size: tuple[int, int],
    srs: str | None,
    max_distance: float | None,
) -> gdal.Dataset:
    """Give every pixel the value of the point closest to its centre on the ground.

    The raster is laid out like the one `gdal.Grid` returns. It declares `NaN` as its no-data
    value, which is what a pixel without a point in reach holds.

    Args:
        x: Finite longitudes of the points, in the angular unit of `srs`.
        y: Finite latitudes of the points, the same length as `x`.
        z: The finite value of each point.
        bounds: `(minx, miny, maxx, maxy)` of the output.
        size: `(width, height)` of the output in pixels.
        srs: A geographic SRS string.
        max_distance: The longest distance in metres to a point, or `None` for no limit.

    Returns:
        gdal.Dataset: A single-band `Float64` raster in memory.

    Raises:
        ValueError: A point or a pixel centre lies beyond a pole.
    """
    minx, miny, maxx, maxy = bounds
    width, height = size
    step_x, step_y = (maxx - minx) / width, (miny - maxy) / height
    lon = minx + (np.arange(width) + 0.5) * step_x
    lat = maxy + (np.arange(height) + 0.5) * step_y

    spatial_ref = sr_from_user_input(srs)
    # Radians in one unit of the coordinates. That unit is not always the degree: some
    # geographic CRSs count in grads.
    unit = spatial_ref.GetAngularUnits()
    furthest = max(np.abs(y).max(), np.abs(lat).max())
    if furthest * unit > np.pi / 2 + 1e-9:
        raise ValueError(
            f"a latitude of {furthest} is beyond the pole. metric='spherical' reads x as the "
            "longitude and y as the latitude, of the points and of the bbox."
        )

    # The tree compares straight lines through the earth. They grow with the angle up to the
    # opposite side of the earth, which is as far away as a point can be.
    angle = np.pi if max_distance is None else max_distance / _EARTH_RADIUS_M
    reach = 2 * np.sin(angle / 2) if angle < np.pi else np.inf
    tree = cKDTree(_unit_vectors(x * unit, y * unit))
    values = np.full((height, width), np.nan)
    rows = max(1, _PIXELS_PER_SEARCH // width)
    for top in range(0, height, rows):
        centres = _unit_vectors(lon * unit, lat[top : top + rows, None] * unit)
        distance, index = tree.query(centres, distance_upper_bound=reach)
        found = np.isfinite(distance)
        values[top : top + rows][found] = z[index[found]]

    result = gdal.GetDriverByName("MEM").Create("", width, height, 1, gdal.GDT_Float64)
    result.SetGeoTransform((minx, step_x, 0.0, maxy, 0.0, step_y))
    result.SetSpatialRef(spatial_ref)
    band = result.GetRasterBand(1)
    band.SetNoDataValue(np.nan)
    band.WriteArray(values)
    return result


def grid_arrays(
    x: Any,
    y: Any,
    z: Any,
    dataset_cls: type[Dataset],
    *,
    algorithm: str = _DEFAULT_ALGORITHM,
    cell_size: float | None = None,
    width: int | None = None,
    height: int | None = None,
    bbox: Bbox | None = None,
    output_srs: str | None = None,
    metric: Literal["planar", "spherical"] = "planar",
    max_distance: float | None = None,
) -> Dataset:
    """Grid raw coordinate arrays with `gdal.Grid` — no geometry ever built.

    The array-native core of the scattered-point bridge. :func:`grid_points`
    (behind :meth:`Dataset.from_points` and
    :meth:`~pyramids.feature.FeatureCollection.interpolate_to_raster`) delegates
    here for a point layer after pulling `x` / `y` / `z` off the geometry,
    and :meth:`Dataset.from_point_arrays` calls it directly on arrays that were
    never wrapped in shapely at all. One core, so the sizing, options and grid call
    are defined once.

    Args:
        x: Point x-coordinates (anything :func:`numpy.asarray` reads as 1-D).
        y: Point y-coordinates, the same length as `x`.
        z: The value to interpolate at each point, the same length as `x`.
        dataset_cls: The :class:`~pyramids.dataset.Dataset` class to wrap the
            result in (so a subclass round-trips).
        algorithm: A `gdal.Grid` algorithm string, e.g.
            `"invdist:power=2.0:smoothing=0.0"`, `"nearest"`, `"linear"`.
        cell_size: Output pixel size in the coordinates' units. Required unless
            both `width` and `height` are given.
        width: Output width in pixels (with `height`, overrides `cell_size`).
        height: Output height in pixels (with `width`, overrides `cell_size`).
        bbox: `(minx, miny, maxx, maxy)` output extent; defaults to the arrays'
            own min/max.
        output_srs: A resolved SRS string (WKT or `"EPSG:<n>"`) to stamp on the
            result, or `None`. `gdal.Grid` labels the output with it; it does
            not reproject.
        metric: How `"nearest"` measures distance. `"planar"` compares coordinates as
            they are. `"spherical"` compares distances on the ground, for longitude and
            latitude.
        max_distance: With the spherical metric, the longest distance in metres at which a
            point still gives a pixel its value. `None` for no limit.

    Returns:
        Dataset: A single-band raster of the interpolated surface.

    Raises:
        ValueError: The arrays are not 1-D of equal length, are empty, a coordinate
            (`x` or `y`) is non-finite, `bbox` is non-finite, every `z` value
            is non-finite (nothing left to interpolate), the bounds are degenerate,
            `cell_size` is not positive, the sizing arguments are insufficient, or
            `metric` and `max_distance` do not fit the rest of the call (see
            :func:`_check_metric`).
        FailedToSaveError: `gdal.Grid` returned no dataset.
    """
    _check_metric(metric, max_distance, algorithm, output_srs)
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    zs = np.asarray(z, dtype=float)
    if xs.ndim != 1 or ys.ndim != 1 or zs.ndim != 1:
        raise ValueError(
            f"grid_arrays expects 1-D arrays; got x.ndim={xs.ndim}, y.ndim="
            f"{ys.ndim}, z.ndim={zs.ndim}."
        )
    if not xs.shape == ys.shape == zs.shape:
        raise ValueError(
            f"grid_arrays: x, y and z must have equal length; got {xs.size}, "
            f"{ys.size} and {zs.size}."
        )
    if xs.size == 0:
        raise ValueError("grid_arrays requires at least one point; got empty arrays.")
    if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
        raise ValueError(
            "grid_arrays: x and y must be finite; got NaN or infinity among the "
            "coordinates. Drop or repair the offending points before gridding."
        )

    if bbox is not None:
        if not np.isfinite(np.asarray(bbox, dtype=float)).all():
            raise ValueError(f"grid_arrays: bbox must be finite, got {bbox!r}.")
        minx, miny, maxx, maxy = (float(v) for v in bbox)
    else:
        minx, miny = float(xs.min()), float(ys.min())
        maxx, maxy = float(xs.max()), float(ys.max())
    out_w, out_h = _resolve_size(
        minx, miny, maxx, maxy, cell_size=cell_size, width=width, height=height
    )

    # Drop points whose value is non-finite -- AFTER fixing the extent above, so a
    # gap does not shrink the output. gdal.Grid's algorithms simply omit a point
    # that has no value, which is what the GeoJSON fallback does (a NaN property is
    # a missing reading, not a zero). Without this, the CSV path would serialise
    # NaN as text that GDAL's CSV reader parses as a real 0.0, silently dragging
    # the interpolated surface toward zero -- so a gauge/sounding table with gaps
    # grids identically through either path.
    finite = np.isfinite(zs)
    if not finite.all():
        xs, ys, zs = xs[finite], ys[finite], zs[finite]
        if xs.size == 0:
            raise ValueError(
                "grid_arrays: every value is non-finite; nothing to interpolate."
            )

    bounds, size = (minx, miny, maxx, maxy), (out_w, out_h)
    if metric == "spherical":
        result = _grid_on_sphere(xs, ys, zs, bounds, size, output_srs, max_distance)
    else:
        result = _grid_planar(xs, ys, zs, bounds, size, output_srs, algorithm)
    return dataset_cls(result)


def grid_points(
    points: GeoDataFrame,
    value_column: str,
    dataset_cls: type[Dataset],
    *,
    algorithm: str = _DEFAULT_ALGORITHM,
    cell_size: float | None = None,
    width: int | None = None,
    height: int | None = None,
    bbox: Bbox | None = None,
    epsg: Any | None = None,
    metric: Literal["planar", "spherical"] = "planar",
    max_distance: float | None = None,
) -> Dataset:
    """Interpolate a point layer's `value_column` onto a grid with `gdal.Grid`.

    Args:
        points: A point :class:`~pyramids.feature.FeatureCollection` /
            :class:`geopandas.GeoDataFrame` carrying `value_column`.
        value_column: Numeric attribute column to interpolate (the Z field).
        dataset_cls: The :class:`~pyramids.dataset.Dataset` class to wrap the
            result in (passed by the classmethod so subclasses round-trip).
        algorithm: A `gdal.Grid` algorithm string, e.g.
            `"invdist:power=2.0:smoothing=0.0"`, `"nearest"`, `"linear"`,
            `"average:radius1=0:radius2=0"`.
        cell_size: Output pixel size (in the points' CRS units). Required unless
            both `width` and `height` are given.
        width: Output width in pixels (overrides `cell_size` for the x axis).
        height: Output height in pixels (overrides `cell_size` for the y axis).
        bbox: `(minx, miny, maxx, maxy)` output extent; defaults to the
            points' total bounds.
        epsg: Output EPSG code; defaults to the points' CRS.
        metric: How `"nearest"` measures distance, as in :func:`grid_arrays`.
        max_distance: The longest distance in metres to a point with the spherical metric,
            as in :func:`grid_arrays`.

    Returns:
        A single-band :class:`~pyramids.dataset.Dataset` of the interpolated
        surface.

    Raises:
        ValueError: `value_column` missing, bounds degenerate, or neither
            `cell_size` nor `width`+`height` provided. Also when `metric` and
            `max_distance` do not fit the rest of the call (see :func:`_check_metric`),
            or the spherical metric is asked of a layer that does not hold `Point`
            geometries only.
        FailedToSaveError: `gdal.Grid` returned no dataset.
    """
    if value_column not in points.columns:
        raise ValueError(
            f"value_column {value_column!r} is not in the points columns: "
            f"{list(points.columns)}"
        )

    output_srs: str | None = None
    if epsg is not None:
        output_srs = f"EPSG:{int(epsg)}"
    elif points.crs is not None:
        output_srs = points.crs.to_wkt()

    if len(points) > 0 and bool((points.geom_type == "Point").all()):
        # A point layer needs no geometry at all for gridding — pull the raw
        # coordinates off the geometry and hand them to the shared array core,
        # which skips the per-point shapely round trip and the GeoJSON encoding.
        grid = grid_arrays(
            points.geometry.x.to_numpy(),
            points.geometry.y.to_numpy(),
            points[value_column].to_numpy(),
            dataset_cls,
            algorithm=algorithm,
            cell_size=cell_size,
            width=width,
            height=height,
            bbox=bbox,
            output_srs=output_srs,
            metric=metric,
            max_distance=max_distance,
        )
    else:
        # This way does not pass through `grid_arrays`, which would refuse these requests.
        _check_metric(metric, max_distance, algorithm, output_srs)
        if metric == "spherical":
            kinds = sorted({str(kind) for kind in points.geom_type})
            raise ValueError(
                "metric='spherical' needs a layer of Point geometries, got "
                f"{', '.join(kinds) or 'no features'}."
            )
        # A non-point layer (or an empty one) keeps the original GeoJSON round trip,
        # which handles whatever geometry gdal.Grid is handed and reads its z from
        # the named attribute column directly.
        if bbox is not None:
            minx, miny, maxx, maxy = (float(v) for v in bbox)
        else:
            minx, miny, maxx, maxy = (float(v) for v in points.total_bounds)
        out_w, out_h = _resolve_size(
            minx, miny, maxx, maxy, cell_size=cell_size, width=width, height=height
        )
        options = gdal.GridOptions(
            format="MEM",
            algorithm=algorithm,
            zfield=value_column,
            outputBounds=[minx, maxy, maxx, miny],
            width=out_w,
            height=out_h,
            outputSRS=output_srs,
        )
        with _feature_ogr.as_vsimem_path(points) as src_path:
            result = gdal.Grid("", src_path, options=options)
        if result is None:
            raise FailedToSaveError(
                f"gdal.Grid returned no dataset for algorithm {algorithm!r}."
            )
        grid = dataset_cls(result)
    return grid
