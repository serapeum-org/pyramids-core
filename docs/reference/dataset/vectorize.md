# Vectorization & Clustering

Raster-to-vector conversion, clustering, and translate. `contour` traces iso-value lines from a
scalar band; `trace_streamlines` traces flow paths through a u/v band pair and stamps each vertex
with its elapsed time.

```mermaid
flowchart LR
    VE(("Vector<br/>ds.vector"))
    VE --> TV["<b>raster → vector</b><br/>to_geodataframe · contour · trace_streamlines"]
    VE --> CL["<b>cluster</b><br/>cluster · to_polygons"]
    VE --> TR["<b>translate</b><br/>translate"]
```

::: pyramids.dataset.engines._Vector
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
