"""Bbox reprojection, at the layer every reader can reach.

`transform` is the package's one bbox reprojection: densified edges through
`pyproj.Transformer.transform_bounds`, with the latitudes clamped when the
destination is geographic.

`split_antimeridian` severs a `west > east` bbox at the 180 degree seam, and
`split_lon_interval` is the rule it applies, for a caller that has only the two
longitudes.

They live under `base` rather than in `feature.bbox` because the coverage
readers need them, and `base` importing `feature` inverts the layering -- it
also pulled geopandas into any process that touched `base._coverage`. Nothing
here needs shapely or geopandas, only pyproj, so the move costs those callers
nothing. `pyramids.feature.bbox` re-exports `transform` and `split_antimeridian`,
so the names callers already use still resolve.

`split_antimeridian` moved down for the same reason `transform` did: the OGC
readers refused a wrapping bbox that `Dataset.spatial.crop` already splits, and fixing
that meant `base._coverage` reaching a primitive that only `feature` could see.
"""

from __future__ import annotations

from pyproj import Transformer

from pyramids.base.crs import crs_from_user_input

#: The four edges of a box, `(west, south, east, north)` or `(minx, miny, maxx, maxy)`.
#:
#: Signatures use this name instead of spelling the tuple out. `crop`, `read_array`, `subset`,
#: `from_bbox` and `fishnet` accept `Bbox | list[float]` on purpose: a box read from a STAC item,
#: GeoJSON or a JSON config is a list, and these are the members it is usually passed to.
Bbox = tuple[float, float, float, float]


def transform(
    bbox: Bbox,
    src_crs: object,
    dst_crs: object,
    densify_pts: int = 21,
) -> Bbox:
    """Reproject a bbox between two CRSes via :func:`pyproj.Transformer.transform_bounds`.

    The four edges are densified to `densify_pts` interior points before
    reprojecting, so curved CRS boundaries are not crudely axis-aligned. When
    the destination CRS is geographic, the returned latitudes are clamped to
    `[-90, 90]` to absorb floating-point overshoot at the poles.

    Args:
        bbox: A `(west, south, east, north)` / `(minx, miny, maxx, maxy)`
            tuple in `src_crs` units.
        src_crs: Source CRS — anything :meth:`pyproj.CRS.from_user_input`
            accepts (EPSG int, `"EPSG:XXXX"`, WKT, or PROJ string).
        dst_crs: Destination CRS, same accepted forms as `src_crs`.
        densify_pts: Number of densification points per edge. Defaults to 21.

    Returns:
        The reprojected `(minx, miny, maxx, maxy)` bbox in `dst_crs` units.

    Raises:
        pyramids.base._errors.CRSError: Either CRS could not be interpreted by
            `pyproj.CRS.from_user_input`.

    Examples:
        - A same-CRS transform is an identity (modulo float noise):
            ```python
            >>> [round(v, 1) for v in transform((-10.0, -5.0, 10.0, 5.0), 4326, 4326)]
            [-10.0, -5.0, 10.0, 5.0]

            ```
        - Reproject WGS84 degrees to Web Mercator metres:
            ```python
            >>> west, south, east, north = transform((0.0, 0.0, 10.0, 10.0), 4326, 3857)
            >>> round(east)
            1113195

            ```
        - Authority strings are accepted for either CRS:
            ```python
            >>> result = transform((0.0, 0.0, 1.0, 1.0), "EPSG:4326", "EPSG:3857")
            >>> round(result[2]) > 0
            True

            ```

    See Also:
        pyramids.feature.bbox: Re-exports this function under the name
            callers used before it moved down to `base`.
    """
    src = crs_from_user_input(src_crs)
    dst = crs_from_user_input(dst_crs)
    transformer = Transformer.from_crs(src, dst, always_xy=True)
    west, south, east, north = bbox
    minx, miny, maxx, maxy = transformer.transform_bounds(
        west, south, east, north, densify_pts=densify_pts
    )
    if dst.is_geographic:
        miny = max(miny, -90.0)
        maxy = min(maxy, 90.0)
    return (minx, miny, maxx, maxy)


def split_lon_interval(west: float, east: float) -> list[tuple[float, float]]:
    """Split a longitude interval into segments that do not wrap.

    An interval with `west > east` crosses the 180 deg meridian and covers
    `west..180` and `-180..east`. Any other interval, including one of zero
    width on the meridian, is a single segment.

    Args:
        west: Western longitude in degrees.
        east: Eastern longitude in degrees.

    Returns:
        One `(west, east)` pair, or two for a crossing interval with the part
        that ends at 180 first.

    Examples:
        - An interval that does not cross the antimeridian is one segment:
            ```python
            >>> split_lon_interval(-10.0, 10.0)
            [(-10.0, 10.0)]

            ```
        - A crossing interval is cut at the meridian:
            ```python
            >>> split_lon_interval(170.0, -170.0)
            [(170.0, 180.0), (-180.0, -170.0)]

            ```

    See Also:
        split_antimeridian: The same cut for a whole bbox.
    """
    if west <= east:
        segments = [(west, east)]
    else:
        segments = [(west, 180.0), (-180.0, east)]
    return segments


def split_antimeridian(bbox: Bbox) -> list[Bbox]:
    """Split a bbox into one or two bboxes, severing the antimeridian.

    Returns the input unchanged (as a single-element list) when `west <= east`.
    When `west > east` the bbox is treated as crossing the 180 deg meridian
    and is split into an eastern `(west, south, 180, north)` and a western
    `(-180, south, east, north)` half.

    Args:
        bbox: A `(west, south, east, north)` tuple in degrees.

    Returns:
        A list of one bbox (no crossing) or two bboxes (crossing), each with
        `west <= east`.

    Examples:
        - A bbox that does not cross the antimeridian is returned as-is:
            ```python
            >>> split_antimeridian((-10.0, -5.0, 10.0, 5.0))
            [(-10.0, -5.0, 10.0, 5.0)]

            ```
        - A crossing bbox is split into an eastern and a western half:
            ```python
            >>> split_antimeridian((175.0, -22.0, -175.0, -12.0))
            [(175.0, -22.0, 180.0, -12.0), (-180.0, -22.0, -175.0, -12.0)]

            ```
        - The two halves can be fed to separate spatial queries:
            ```python
            >>> halves = split_antimeridian((170.0, 0.0, -170.0, 10.0))
            >>> [round(h[2] - h[0], 1) for h in halves]
            [10.0, 10.0]

            ```

    See Also:
        split_lon_interval: The same cut for a bare pair of longitudes.
    """
    west, south, east, north = bbox
    return [
        (seg_west, south, seg_east, north)
        for seg_west, seg_east in split_lon_interval(west, east)
    ]
