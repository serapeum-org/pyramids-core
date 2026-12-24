# Vectorization & Clustering

Raster-to-vector conversion, clustering, and translate. `contour` traces iso-value lines from a
scalar band; `trace_streamlines` traces flow paths through a u/v band pair and stamps each vertex
with its elapsed time, and `trace_particles` does the same through a flow that changes in time,
reading one band pair per time step and interpolating between them.

```mermaid
flowchart LR
    VE(("Vector<br/>ds.vector"))
    VE --> TV["<b>raster → vector</b><br/>to_geodataframe · contour<br/>trace_streamlines · trace_particles"]
    VE --> CL["<b>cluster</b><br/>cluster · to_polygons"]
    VE --> TR["<b>translate</b><br/>translate"]
```

::: pyramids.dataset.engines._Vector
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
