"""Option objects shared by the OGC readers of rasters and of features.

Six factories read from an OGC service: `from_wcs`, `from_wms`, `from_wmts` and
`from_ogc_coverages` on `Dataset`, `from_wfs` and `from_ogc_features` on
`FeatureCollection`. The same keywords travel together through all of them. Each such
group is a frozen dataclass here, and is accepted in the place of the argument that
leads the group, so no factory needs another parameter for it.

The objects live in `base` because `pyramids.dataset` and `pyramids.feature` both need
them. Import them from `pyramids.ogc`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pyramids.base._bbox import Bbox
from pyramids.base._option_objects import resolve_options


@dataclass(frozen=True)
class OgcService:
    """How to reach an OGC service.

    Accepted as the `endpoint` of all six OGC factories, in place of a URL. `auth` and
    `timeout` are then taken from the object, and passing one of them as well raises
    `ValueError`.

    Attributes:
        endpoint: URL of the service.
        auth: `(username, password)` for HTTP Basic auth, or `None`. Left out of the
            `repr`, so that it does not end up in a log.
        timeout: HTTP timeout in seconds.

    Examples:
        - Describe a service once and read several coverages from it:
            ```python
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.ogc import OgcService
            >>> soil = OgcService("https://maps.isric.org/mapserv?map=/map/nitrogen.map", timeout=120)
            >>> soil.timeout
            120
            >>> top, deep = (  # doctest: +SKIP
            ...     Dataset.from_wcs(soil, coverage=name, bbox=(5.0, 51.0, 6.0, 52.0))
            ...     for name in ("nitrogen_0-5cm_mean", "nitrogen_60-100cm_mean")
            ... )

            ```
        - The credentials are not printed:
            ```python
            >>> from pyramids.ogc import OgcService
            >>> OgcService("https://host/ows", auth=("me", "secret"))
            OgcService(endpoint='https://host/ows', timeout=60.0)

            ```
    """

    endpoint: str
    auth: tuple[str, str] | None = field(default=None, repr=False)
    timeout: float = 60.0


@dataclass(frozen=True)
class OgcWindow:
    """Which part of a raster to ask an OGC service for, and how finely.

    Accepted as the `bbox` of `from_wcs`, `from_wms`, `from_wmts` and
    `from_ogc_coverages`, in place of the plain tuple. `crs` and `resolution` are then
    taken from the object, and passing one of them as well raises `ValueError`.

    The readers do not agree on the units of `resolution`, and the object does not
    change that:

    - `from_wcs`: units of `output_crs`, or of the coverage's own CRS without one
    - `from_wms`: units of `crs`
    - `from_wmts` and `from_ogc_coverages`: units of the layer's or coverage's own CRS

    Attributes:
        bbox: `(minx, miny, maxx, maxy)` in `crs`. `minx > maxx` is a box across the
            180 degree meridian.
        crs: CRS of `bbox`. `from_ogc_coverages` reads lon/lat only, so it refuses any
            other value than the default.
        resolution: Pixel size, one number or an `(x, y)` pair, or `None` for the
            reader's own choice.

    Examples:
        - Read the same area from two services:
            ```python
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.ogc import OgcWindow
            >>> area = OgcWindow((5.0, 51.0, 6.0, 52.0))
            >>> area.crs
            'EPSG:4326'
            >>> soil = Dataset.from_wcs(wcs_url, coverage="soc", bbox=area)  # doctest: +SKIP
            >>> relief = Dataset.from_ogc_coverages(  # doctest: +SKIP
            ...     ogc_url, coverage="srtm", bbox=area
            ... )

            ```
    """

    bbox: Bbox
    crs: str = "EPSG:4326"
    resolution: float | tuple[float, float] | None = None


@dataclass(frozen=True)
class OgcOutput:
    """What to do with a raster once an OGC service has returned it.

    Accepted as the `output` of `from_wcs`, `from_wms`, `from_wmts` and
    `from_ogc_coverages`, in place of a path. `output_crs` and `resample` are then taken
    from the object, and passing one of them as well raises `ValueError`.

    Attributes:
        path: Path of a GeoTIFF to write as well, or `None` to only return the raster.
        crs: CRS to reproject to, in any form `to_crs` accepts, or `None` to keep the one
            that the service returned.
        resample: Resampling method. `from_wmts` also uses it to cut the window out of
            the tiles.

    Examples:
        - Give every layer of a project the same grid, without writing files:
            ```python
            >>> from pyramids.dataset import Dataset
            >>> from pyramids.ogc import OgcOutput
            >>> metric = OgcOutput(crs="EPSG:3035", resample="bilinear")
            >>> metric.path is None
            True
            >>> soil = Dataset.from_wcs(  # doctest: +SKIP
            ...     wcs_url, coverage="soc", bbox=(5.0, 51.0, 6.0, 52.0), output=metric
            ... )

            ```
        - Write one of them as well:
            ```python
            >>> from dataclasses import replace
            >>> from pyramids.ogc import OgcOutput
            >>> metric = OgcOutput(crs="EPSG:3035", resample="bilinear")
            >>> replace(metric, path="soil.tif")
            OgcOutput(path='soil.tif', crs='EPSG:3035', resample='bilinear')

            ```
    """

    path: str | Path | None = None
    crs: str | None = None
    resample: str = "nearest"


def resolve_service(
    endpoint: str | OgcService, auth: tuple[str, str] | None, timeout: float
) -> OgcService:
    """Return the service that a factory was given, as a URL or as an object.

    Args:
        endpoint: The factory's `endpoint`.
        auth: Its `auth`.
        timeout: Its `timeout`.

    Returns:
        `endpoint` itself when it is an object, or one built from the three.

    Raises:
        ValueError: `endpoint` is an object, and `auth` or `timeout` was passed as well.
    """
    if isinstance(endpoint, OgcService):
        service = resolve_options(
            endpoint, OgcService, "endpoint", auth=auth, timeout=timeout
        )
    else:
        service = OgcService(endpoint, auth=auth, timeout=timeout)
    return service


def resolve_window(
    bbox: Bbox | OgcWindow, crs: str, resolution: float | tuple[float, float] | None
) -> OgcWindow:
    """Return the window that a factory was given, as a tuple or as an object.

    Args:
        bbox: The factory's `bbox`.
        crs: Its `crs`.
        resolution: Its `resolution`.

    Returns:
        `bbox` itself when it is an object, or one built from the three.

    Raises:
        ValueError: `bbox` is an object, and `crs` or `resolution` was passed as well.
    """
    if isinstance(bbox, OgcWindow):
        window = resolve_options(
            bbox, OgcWindow, "bbox", crs=crs, resolution=resolution
        )
    else:
        window = OgcWindow(bbox, crs=crs, resolution=resolution)
    return window


def resolve_output(
    output: str | Path | OgcOutput | None, output_crs: str | None, resample: str
) -> OgcOutput:
    """Return what to do with the result, given as a path or as an object.

    Args:
        output: The factory's `output`.
        output_crs: Its `output_crs`.
        resample: Its `resample`.

    Returns:
        `output` itself when it is an object, or one built from the three.

    Raises:
        ValueError: `output` is an object, and `output_crs` or `resample` was passed as
            well.
    """
    if isinstance(output, OgcOutput):
        resolved = resolve_options(
            output,
            OgcOutput,
            "output",
            prefix="output_",
            output_crs=output_crs,
            resample=resample,
        )
    else:
        resolved = OgcOutput(output, crs=output_crs, resample=resample)
    return resolved
