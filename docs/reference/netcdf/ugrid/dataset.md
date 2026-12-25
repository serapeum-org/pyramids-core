# MeshDataset

Top-level container for UGRID NetCDF mesh data. Provides the
user-facing API for reading, writing, inspecting, and operating
on unstructured mesh data.

`MeshDataset` keeps construction and metadata on the class and reaches everything else through its engines, such
as `mesh.spatial.crop(...)`. The engines delegate the heavy lifting to the sibling modules of the subpackage
(spatial ops, interpolation, I/O, plotting):

```mermaid
flowchart LR
    U["MeshDataset"]
    U -->|"crop"| SP["spatial.clip_mesh<br/>spatial.subset_by_bounds"]
    U -->|"to_dataset"| IN["interpolation.mesh_to_grid"]
    U -->|"read_file · to_file"| IO["io.parse_ugrid_topology<br/>io.write_ugrid_topology"]
    U -->|"plot · plot_outline"| PL["plot.plot_mesh_data<br/>plot.plot_mesh_outline"]
    U -->|"metadata"| MD["MeshMetadata"]
```

See the [subpackage overview](index.md) for how `MeshDataset` composes `Mesh2d`, `Connectivity`, and
`MeshVariable`.

::: pyramids.netcdf.ugrid.MeshDataset
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
        # The `_MeshFacades` mixin supplies nothing public today
        # (`tests/guards/test_docs_reference_pages.py`), so this only keeps the page whole if it
        # does again.
        inherited_members: true

## Attaching a results file

::: pyramids.netcdf.ugrid.engines.variables._MeshVariables.attach_data
    options:
        show_root_heading: true
        show_source: false
        show_root_full_path: false
        heading_level: 3
