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
