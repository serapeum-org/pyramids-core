# Mesh1d

UGRID `topology_dimension == 1` data: river networks and 1-D hydraulic models.

Nodes plus an edge-node connectivity table, with **no faces** — the core element is the edge, so
there are no centroids or areas, and there is no `n_face`. `Mesh1d` is a standalone sibling of
`Mesh2d`, holding plain numpy arrays with no GDAL objects and no dependency on `Mesh2d`.

It offers edge lengths and midpoints, bounds, nearest-neighbour KD-trees on both nodes and edge
midpoints, and a topological sort for upstream/downstream ordering.

**Sorting an undirected network.** `sort()` uses the stored edge directions when the network was
built with `directed=True`. Otherwise name the outlet — `sort(outlet=<node>)` — and the orientation
is derived from it: every edge is directed from its end farther from the outlet towards its nearer
end. A network stores no elevation, so the outlet cannot be guessed; with no `outlet` the error
lists the degree-1 nodes that are candidates. An edge whose two ends are the same distance from the
outlet (an odd cycle) has no defensible direction and is refused by name.

**Reading and writing.** A 1D mesh with its results is a `MeshDataset`, and goes to UGRID NetCDF and back:

```python
river = MeshDataset.from_mesh1d(node_x, node_y, edges, data={"level": level}, data_locations={"level": "node"})
river.io.to_file("river.nc")
back = MeshDataset.read_file("river.nc")     # back.mesh is a Mesh1d
```

`Mesh1d.to_file` and `Mesh1d.read_file` do the same for the topology alone.

- **A branch layer comes along.** A file can hold a `network1d` layer beside the mesh, for example one written with
  `to_file(network=...)`. The mesh is read, and the layer is its `network`.
- **A plugin comes first in `Mesh1d.read_file`.** If an installed `pyramids.mesh_drivers` plugin claims the file, it
  reads it. `driver="ugrid"` asks for the built-in reader, also where the plugin fails.
- **Nodes without x and y need a plugin.** D-Flow FM can store the nodes as a branch and an offset only. The built-in
  reader says so instead of guessing, and `MeshDataset.read_file` then asks an installed plugin. A file that lists x and
  y as well, such as a D-Flow FM map file, is read without one, with the CRS of its `epsg` attribute.
- **The branch and offset of each node are not kept.** The built-in reader takes x and y from such a file and leaves out
  where each node lies on its branch, so writing the mesh again loses that. Name a plugin with `driver=` to keep it.
- `directed=True` is not stored, because UGRID has no attribute for it. A mesh reads back undirected.

**Branch+offset node geometry.** A D-Flow FM / D-HYDRO 1D network stores its computational nodes as
a branch index plus an along-branch offset (a chainage), not as explicit x/y. Turning that pair into
coordinates is a linear-referencing derivation, which belongs here rather than in a driver:
`place_nodes_on_network` takes each node's branch index and offset plus the branches' polyline
geometry and returns the node x/y, honouring a declared per-branch `edge_length` as the chainage
basis when it differs from the digitised chord length. A driver reads the raw arrays and feeds them
in; the math lives in pyramids.

::: pyramids.netcdf.ugrid.linear_referencing.place_nodes_on_network
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3

::: pyramids.netcdf.ugrid.mesh1d.Mesh1d
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
        inherited_members: true
