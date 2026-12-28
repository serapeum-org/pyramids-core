# OGC Reader Options

`Dataset.from_wcs`, `from_wms`, `from_wmts` and `from_ogc_coverages`, and `FeatureCollection.from_wfs` and
`from_ogc_features`, take their options as separate keywords. The ones that belong together can also be given as one
object from `pyramids.ogc`, in the place of the argument that leads the group:

| Object | Given as | Stands for | Accepted by |
|---|---|---|---|
| `OgcService` | `endpoint` | `endpoint`, `auth`, `timeout` | all six |
| `OgcWindow` | `bbox` | `bbox`, `crs`, `resolution` | the four raster readers |
| `OgcOutput` | `output` | `output`, `output_crs`, `resample` | the four raster readers |

Give a group in one form or the other. Mixing the two raises `ValueError`.

::: pyramids.ogc
    options:
        show_root_heading: true
        show_source: true
        heading_level: 2
        members_order: source
