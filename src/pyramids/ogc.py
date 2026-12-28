"""Public option objects of the OGC readers.

`Dataset.from_wcs`, `from_wms`, `from_wmts` and `from_ogc_coverages`, and
`FeatureCollection.from_wfs` and `from_ogc_features`, take their options as separate
keywords. The ones that belong together can also be given as one object, which is worth
it when several calls share them:

- :class:`OgcService`, as `endpoint`: the URL, the credentials and the timeout.
- :class:`OgcWindow`, as `bbox` of the raster readers: the box, its CRS and the
  resolution.
- :class:`OgcOutput`, as `output` of the raster readers: the path, the CRS to reproject
  to and the resampling method.

Give a group in one form or the other. Mixing the two raises `ValueError`.
"""

from __future__ import annotations

from pyramids.base._ogc_options import OgcOutput, OgcService, OgcWindow

__all__ = ["OgcOutput", "OgcService", "OgcWindow"]
