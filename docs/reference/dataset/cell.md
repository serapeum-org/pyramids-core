# Cell & Coordinate Operations

Cell coordinate retrieval, cell polygons/points, and map-to-array coordinate conversions.

`rowcol` is the one world-to-array-index method: it takes scalars, sequences or a point
table (`FeatureCollection` / `GeoDataFrame` / `DataFrame`), inverts the exact affine so
non-square and rotated grids are handled, and places a coordinate on a cell boundary in
the cell that contains it. `xy` is its inverse. `nearest_cell` and
`map_to_array_coordinates` are deprecated aliases of `rowcol(points, clip=True)`.

```mermaid
flowchart LR
    CE(("Cell<br/>ds.cell"))
    CE --> G["<b>cell geometry</b><br/>get_cell_coords · cell_area<br/>(cell points/polygons via Dataset.to_geodataframe)"]
    CE --> P["<b>pixel ↔ map</b><br/>rowcol — coords or point table<br/>xy"]
```

::: pyramids.dataset.engines._Cell
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
