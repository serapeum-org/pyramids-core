# Georeferencing (GCPs & RPCs)

```mermaid
flowchart LR
    GE(("Georef<br/>ds.georef"))
    GE --> GC["<b>ground-control points</b><br/>gcps · gcp_count · gcp_projection<br/>has_gcps · set_gcps"]
    GE --> RP["<b>rational-polynomial coeffs</b><br/>rpcs · has_rpcs · set_rpcs"]
    GE --> WA["<b>warp to a map grid</b><br/>orthorectify · georeference"]
```

Read, attach, and warp-from **ground-control points** and **rational-polynomial coefficients** to
georeference raw / un-orthorectified imagery — the one case where a raster is not described by a simple
affine geotransform. Reached through `ds.georef` — `ds.georef.gcps`, `ds.georef.set_gcps`,
`ds.georef.georeference`, `ds.georef.rpcs`, `ds.georef.set_rpcs`, `ds.georef.orthorectify`. The
same-named facades on `Dataset` were removed at 0.90.0 (#1645); the accessor is the only spelling.

Everything routes through GDAL — pyramids does not implement any sensor model itself.

::: pyramids.dataset.engines._Georef
    options:
        show_root_heading: true
        show_source: true

::: pyramids.dataset._gcp.GroundControlPoint
    options:
        show_root_heading: true
        show_source: true
