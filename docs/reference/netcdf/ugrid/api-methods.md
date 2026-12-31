# MeshDataset — Complete Method Reference

`MeshDataset` keeps a few things on the class: opening and building, properties and attributes, dropping time steps,
units, summaries and joining. The rest is behind an accessor, so a crop is `mesh.spatial.crop(...)` and not
`mesh.crop(...)`. This page lists every public method and property, by the place it is called from.

| Accessor | What is there |
|----------|---------------|
| [`mesh`](#on-the-dataset) | Opening, building, properties, attributes, dropping time steps, summaries, joining |
| [`mesh.variables`](#meshvariables) | The variables, and adding, dropping or renaming one |
| [`mesh.io`](#meshio) | Files, bytes, zarr, STAC, and conversion to a raster |
| [`mesh.interop`](#meshinterop) | xarray, pandas, dask and plain dicts |
| [`mesh.analysis`](#meshanalysis) | Values: arithmetic, gaps, statistics, sampling, comparison |
| [`mesh.selection`](#meshselection) | Time steps, layers and faces: selecting, reducing, fitting along time |
| [`mesh.spatial`](#meshspatial) | Cropping, CRS and regridding |
| [`mesh.terrain`](#meshterrain) | Slope, aspect and hillshade |
| [`mesh.topology`](#meshtopology) | Boundary, components, masks and shape of the faces |
| [`mesh.vector`](#meshvector) | Tables, polygons, contours and flow paths |
| [`mesh.glyph`](#meshglyph) | Plots, animations and images |

A method leaves the mesh as it was, unless its description says "in place".

---

## On the dataset

### Open and build

| Method | Description |
|--------|-------------|
| `MeshDataset.read_file(path, mesh_name, driver, lazy, **options)` | Open a UGRID/2DM/Selafin/DFSU/XMDF file |
| `MeshDataset.read_all(path, driver, lazy, **options)` | Read every topology in a file |
| `MeshDataset.mesh_names(path, driver)` | Names of the topologies in a file |
| `MeshDataset.open_mfdataset(paths, *, chunks, driver, mesh_name, ...)` | Many files on one topology, stacked on time |
| `MeshDataset.from_bytes(data, *, suffix)` | Read from an in-memory buffer |
| `MeshDataset.from_zarr(store, **kwargs)` | Read from a zarr store |
| `MeshDataset.from_xarray(ds)` | Read from an `xarray.Dataset` in the UGRID-CF encoding |
| `MeshDataset.from_dict(payload)` | Rebuild a mesh from what `mesh.interop.to_dict` returns |
| `MeshDataset.from_arrays(node_x, node_y, face_node_connectivity, data, ...)` | Create from numpy arrays |
| `MeshDataset.from_mesh1d(node_x, node_y, edge_node_connectivity, data, ...)` | The same on a 1-D topology |
| `MeshDataset.from_structured(dataset, band_names, mesh_name)` | Build a mesh from a raster, one face per cell |
| `MeshDataset.from_geodataframe(gdf, mesh_name)` | Build a mesh from polygons, one face each |
| `MeshDataset.combine_partitions(partitions, *, owner, ...)` | Stitch MPI-partitioned meshes into one global mesh |
| `mesh.copy()` | Deep copy |

`open_mfdataset(..., chunks=...)` forwards to the compute backend instead of reading eagerly.
It needs a `pyramids-lazy` that provides `open_mesh_mfdataset`, and raises a branded error naming
the upgrade when the installed one does not. `chunks=None` (the default) is
the eager read and needs no backend. `sort=` is forwarded to the backend and means the same on
both paths.

### Properties

| Property | Description |
|--------|-------------|
| `mesh.mesh` | The topology: a `Mesh2d`, or a `Mesh1d` for a 1-D mesh |
| `mesh.mesh_name` | Name of the mesh topology variable |
| `mesh.n_node` | Number of mesh nodes |
| `mesh.n_face` | Number of mesh faces |
| `mesh.n_edge` | Number of mesh edges |
| `mesh.variable_names` | Names of all data variables |
| `mesh.coordinate_names` | The variables marked as CF auxiliary coordinates |
| `mesh.file_name` | The file the mesh was read from, or `None` if built in memory or joined from several |
| `mesh.nbytes` | Size of the data variables in bytes, without reading them |
| `mesh.metadata` | Full metadata summary (`MeshMetadata`) |
| `mesh.global_attributes` | File-level NetCDF attributes dict |
| `mesh.cf_history` | The recorded processing steps, one per line, or `""` |
| `mesh.crs` | CRS as `pyproj.CRS`, or `None` |
| `mesh.epsg` | EPSG code of the CRS, or `None` |
| `mesh.crs_wkt` | CRS as WKT string, or `None` |
| `mesh.bounds` | Bounding box as a one-row `GeoDataFrame` polygon |
| `mesh.total_bounds` | Bounding box `[minx, miny, maxx, maxy]` as a NumPy array |
| `mesh.top_left_corner` | North-west corner `[minx, maxy]` |
| `mesh.dimension_names` | Names of the dimensions the data variables span, or `None` |
| `mesh.dimension_sizes` | Length of each of those dimensions |
| `mesh.coords` | `{name: values}` for the dimensions that carry a coordinate |
| `mesh.time_stamp` | Time stamps: dates, or plain numbers if the axis names none; `None` without one |
| `mesh.layer_coordinate` | Vertical coordinate of a uniform-layer 3-D mesh, or `None` |
| `mesh.layer_values` | Layer coordinate values, or `None` |
| `mesh.n_layer` | Number of vertical layers, or `None` |
| `mesh.n_layer_interface` | Number of layer interfaces, or `None` |
| `mesh.volume_topology` | Ragged vertical layering, or `None` |
| `mesh.n_volume` | Total number of 3-D volumes, or `None` |
| `mesh.groups` | Named sets of nodes, faces or edges, by name; `{}` without any |
| `mesh.boundary_node_strings` | The boundary node-strings that the file declares, in order; `()` without any |
| `mesh.network` | The `network1d` branch layer that a 1-D mesh refers to, or `None` |

!!! warning "Behaviour change: `time_stamp` carries decoded dates"

    For a file whose time variable declares CF `units` (`"<interval> since <origin>"`),
    `time_stamp` and `interop.to_dataframe()["time"]` return **decoded stamps** — `numpy.datetime64`
    for the Gregorian calendar family, `cftime` objects for a model calendar such as
    `360_day`. They previously returned positional integers for those files.

    ```python
    # before
    mesh.time_stamp             # [0, 1]
    # after
    mesh.time_stamp             # [datetime64('2001-05-05T00:00:05'), ...]
    ```

    Code that treated the values as integers (`mesh.time_stamp[0] + 1`, or comparing against
    `0`) needs updating. A file whose time carries **no** CF time units reports its stored
    numbers, and one with no time coordinate at all still reports positional indices.

    This lands as a behaviour change within the `0.x` line rather than as a major release:
    returning positional indices for a file that states its stamps was the defect
    [#1381](https://github.com/serapeum-org/pyramids-core/issues/1381) describes, so the decoded
    values are the fix. The note is here because the element type nevertheless changes for
    files that already carried CF units.

### Variables, attributes and summaries

A `MeshDataset` reads like a mapping of its variables: `mesh["depth"]`, `"depth" in mesh`, `len(mesh)` and
`for name in mesh` work too.

| Method | Description |
|--------|-------------|
| `mesh.keys()` | Names of the variables |
| `mesh.values()` | The variables |
| `mesh.items()` | `(name, variable)` pairs |
| `mesh.get(key, default)` | The variable, or `default` when there is none |
| `mesh.get_dimension_values(name)` | Coordinate values of a time or layer dimension, or `None` |
| `mesh.set_global_attribute(name, value)` | Return a new dataset with the attribute set |
| `mesh.delete_global_attribute(name)` | Return a new dataset without the attribute |
| `mesh.convert_units(target, variable_name)` | Convert values to target units (shared affine table) |
| `mesh.refresh_metadata(open_options)` | Read the metadata again, in place; attributes set in memory are lost |
| `mesh.info(buf, drivers)` | Print human-readable summary |
| `mesh.summary(variables, *, metrics, skipna, ddof)` | Per-variable summary table |
| `mesh.plot(*args, **kwargs)` | Plot a variable; the same as `mesh.glyph.plot` |

### Drop time steps

| Method | Description |
|--------|-------------|
| `mesh.drop_isel(indices)` | Drop time steps by position |
| `mesh.drop_sel(values)` | Drop time steps by coordinate value |
| `mesh.drop_duplicates(*, keep)` | Keep `first`/`last` of each distinct time stamp, or drop repeats |

### Join

| Method | Description |
|--------|-------------|
| `mesh.concat(others)` | Concatenate datasets on the same mesh along time |
| `mesh.merge(others, *, compat)` | Merge the variables of datasets on the same mesh |

---

## `mesh.variables`

A read-only `{name: MeshVariable}` mapping. The methods that change something return a new dataset.

| Method | Description |
|--------|-------------|
| `mesh.variables.get(key, default)` | The variable, or `default` when there is none |
| `mesh.variables.keys()` | Names of the variables |
| `mesh.variables.values()` | The variables |
| `mesh.variables.items()` | `(name, variable)` pairs |
| `mesh.variables.with_variable(name, data, *, location, nodata)` | Add or replace a variable |
| `mesh.variables.drop_variables(names)` | Drop one or more variables |
| `mesh.variables.rename_variable(old, new)` | Rename a variable |
| `mesh.variables.attach_data(path, driver, lazy)` | Add the variables of a results file |

---

## `mesh.io`

Files and formats, and the way from a mesh to a raster and back.

| Method | Description |
|--------|-------------|
| `mesh.io.to_file(path, driver, *, network, **options)` | Write to file |
| `mesh.io.to_bytes()` | Serialize to in-memory NetCDF bytes |
| `mesh.io.to_zarr(store, **kwargs)` | Write to a zarr store, through xarray |
| `mesh.io.to_kerchunk(output_path, *, inline_threshold, ...)` | Index the source file in a kerchunk JSON manifest |
| `mesh.io.combine_kerchunk(paths, output_path, *, concat_dims, ...)` | One manifest over many files on one topology |
| `mesh.io.to_stac_item(item_id, *, asset_href, datetime, start_datetime, ...)` | Describe the mesh as a STAC Item |
| `mesh.io.to_xyz(variable)` | Table of each element's centre and value, a row per element and time step |
| `mesh.io.write_array(variable, array)` | Replace the values of a variable in place |
| `mesh.io.to_dataset(variable_name, cell_size, method, bounds, epsg, nodata)` | Rasterize to regular-grid `Dataset` |
| `mesh.io.rasterize_like(reference, variable_name, ...)` | Interpolate a variable onto the grid of an existing raster |
| `mesh.io.burn(geometry, value, *, name, fill, all_touched)` | Burn vector geometry onto faces |

---

## `mesh.interop`

Other libraries' containers.

| Method | Description |
|--------|-------------|
| `mesh.interop.to_xarray()` | Convert to an `xarray.Dataset` in the UGRID-CF encoding |
| `mesh.interop.to_dataframe(variables, *, dropna)` | Table of the values, a row per element and time step |
| `mesh.interop.to_dask_dataframe(variables, *, dropna, npartitions)` | The lazy sibling of `to_dataframe` |
| `mesh.interop.to_dict(*, data)` | Structure and values as a nested dict |

---

## `mesh.analysis`

Work on the values of a variable. `variable_name` may be left out when the mesh has one variable.

### Values

| Method | Description |
|--------|-------------|
| `mesh.analysis.apply(func, variable_name)` | Apply a function elementwise, keeping the shape |
| `mesh.analysis.calc(expr, *others, variable_name, dtype)` | Evaluate a string expression over several meshes |
| `mesh.analysis.combine(other, func, *, variable_name, no_data_value)` | Combine a variable of two meshes |
| `mesh.analysis.where(cond, other, variable_name, *, drop)` | Keep the selected elements, mask or drop the rest |
| `mesh.analysis.clip(min, max, variable_name, bound_names)` | Clamp values to `[min, max]` |
| `mesh.analysis.round(decimals, variable_name)` | Round to N decimal places |
| `mesh.analysis.astype(dtype, variable_name, *, no_data_value)` | Cast variable to a different dtype |
| `mesh.analysis.isin(test_elements, variable_name)` | Boolean mask for set membership |
| `mesh.analysis.fill_domain(value, variable_name)` | Set every element that holds data to one value |
| `mesh.analysis.normalize(variable_name)` | Values rescaled to 0–1, as an array |
| `mesh.analysis.percentile_stretch(lower, upper, *, variable_name)` | Rescale so two percentiles become 0 and 1 |
| `mesh.analysis.match_histogram(reference, *, variable_name, ...)` | Match another variable's distribution |
| `mesh.analysis.to_location(location, variable_name)` | Remap a variable to the nodes, edges or faces |

### Gaps

| Method | Description |
|--------|-------------|
| `mesh.analysis.isnull(variable_name)` | Boolean mask — `True` where missing |
| `mesh.analysis.notnull(variable_name)` | Boolean mask — `True` where valid |
| `mesh.analysis.fillna(value, variable_name)` | Replace missing values |
| `mesh.analysis.fill_na_spatial(variable_name, *, max_distance)` | Fill gaps from nearest valid element |
| `mesh.analysis.laplace_interpolate(variable_name, *, use_weights, direct_solve)` | Fill gaps via Laplace's equation |
| `mesh.analysis.masked_values(variable_name)` | Values with NaN where they are missing or the element is inactive |

### Statistics

| Method | Description |
|--------|-------------|
| `mesh.analysis.stats()` | Min, max, mean and standard deviation of each variable |
| `mesh.analysis.get_histogram(bins, value_range, variable_name, *, min_value, ...)` | Histogram counts and bin edges |
| `mesh.analysis.zonal_stats(zones, *, variable_name, stats, weighted, time_index)` | Aggregate within polygon zones |
| `mesh.analysis.focal_mean(rings, variable_name, reach)` | Mean over each face's k-ring neighbourhood |
| `mesh.analysis.focal_std(rings, variable_name, reach)` | Standard deviation over the same neighbourhood |
| `mesh.analysis.focal_apply(func, rings, variable_name, reach)` | Arbitrary aggregation over the same neighbourhood |
| `mesh.analysis.mean(*, skipna)` | Mean over time |
| `mesh.analysis.sum(*, skipna)` | Sum over time |
| `mesh.analysis.min(*, skipna)` | Minimum over time |
| `mesh.analysis.max(*, skipna)` | Maximum over time |
| `mesh.analysis.std(*, skipna)` | Std-dev over time |
| `mesh.analysis.var(*, skipna)` | Variance over time |

### Sampling

| Method | Description |
|--------|-------------|
| `mesh.analysis.extract(*, variable_name, exclude_value)` | Every value of a variable, without its gaps |
| `mesh.analysis.extract_series(features, variable_name)` | The time series at each feature, as a `SamplingDataset` |
| `mesh.analysis.sample(variable_name, x, y, *, points, method, ...)` | Values at points, given as x/y or a table |
| `mesh.analysis.sample_line(line, variable_name)` | Sample along a line geometry |
| `mesh.analysis.sample_random(n, variable_name, seed)` | Draw N random spatial samples |

### Domain and distance

| Method | Description |
|--------|-------------|
| `mesh.analysis.footprint(variable_name, exclude_values)` | Outlines of the faces that hold data, as a table |
| `mesh.analysis.data_extent(variable_name)` | Bounding box of the faces that hold data |
| `mesh.analysis.domain_area(variable_name, *, unit, time_index)` | Area of the mesh, or of a variable's data |
| `mesh.analysis.count_domain_cells(variable_name, *, time_index)` | Number of faces, or of those that hold data |
| `mesh.analysis.proximity(target_faces, ...)` | Distance to the nearest target, in faces or on the ground |
| `mesh.analysis.sieve(threshold, variable_name, *, method, mask)` | Blank small regions, or merge small patches |

### Comparison

| Method | Description |
|--------|-------------|
| `mesh.analysis.equals(other)` | Same mesh, EPSG code and values |
| `mesh.analysis.identical(other)` | Also the same types, no-data values, CRS text and attributes |
| `mesh.analysis.broadcast_equals(other)` | Same values once axes of length 1 are stretched |

---

## `mesh.selection`

Work along time, and the choice of layers and faces.

### Select

| Method | Description |
|--------|-------------|
| `mesh.selection.isel(time, *, element)` | Select by position |
| `mesh.selection.sel(time, *, method, tolerance)` | Select time steps by coordinate value |
| `mesh.selection.subset(variable, *, time, bbox, crs, densify)` | One variable over some steps and a box |
| `mesh.selection.head(n)` | Keep first N time steps |
| `mesh.selection.tail(n)` | Keep last N time steps |
| `mesh.selection.thin(step)` | Keep every step-th time step |
| `mesh.selection.squeeze()` | Drop time dim when length 1 |
| `mesh.selection.sortby(*, ascending)` | Sort time steps by coordinate value, ascending or descending |
| `mesh.selection.isel_layer(index)` | Select along layer axis by position |
| `mesh.selection.sel_layer(value)` | Select along layer axis by value |
| `mesh.selection.collapse_layer(layer, *, location)` | Reduce a 3-D mesh to a 2-D field |

### Reduce and aggregate

| Method | Description |
|--------|-------------|
| `mesh.selection.reduce(how, *, skipna, ...)` | Reduce the time dimension, whole or in groups (the mean by default) |
| `mesh.selection.resample(freq, how, *, skipna, q)` | Bin the time axis by calendar and reduce |
| `mesh.selection.groupby_bins(bins, how, right, include_lowest, skipna, q)` | Bin the time axis by stamp and reduce |
| `mesh.selection.coarsen(window, how, variable_name, *, boundary, skipna, q)` | Block-aggregate time |
| `mesh.selection.rolling(window, how, *, center, min_periods, q, dim)` | Rolling-window reduction |
| `mesh.selection.rolling_exp(alpha, *, how)` | Smooth with exponentially decaying weights |
| `mesh.selection.weighted(variable_name, *, how, time_index, skipna, q)` | Area-weighted statistic of a face variable |
| `mesh.selection.argmin(*, skipna)` | Time index of each element's min |
| `mesh.selection.argmax(*, skipna)` | Time index of each element's max |
| `mesh.selection.idxmin(*, skipna)` | Time coordinate of each element's min |
| `mesh.selection.idxmax(*, skipna)` | Time coordinate of each element's max |

### Along time

| Method | Description |
|--------|-------------|
| `mesh.selection.cumsum(*, skipna)` | Cumulative sum along time |
| `mesh.selection.cumprod(*, skipna)` | Cumulative product along time |
| `mesh.selection.cumulative()` | Accumulate, in the accessor form of xarray |
| `mesh.selection.cumulative_integrate(variable_name)` | Running integral along time (keeps the axis) |
| `mesh.selection.integrate(variable_name)` | Definite integral along time (consumes the axis) |
| `mesh.selection.differentiate(variable_name)` | Derivative along time, honouring the coordinate spacing |
| `mesh.selection.diff(n, *, label)` | Discrete difference along time; `label` picks the stamped edge |
| `mesh.selection.shift(periods, *, fill_value)` | Shift along time; vacated steps take `fill_value` (NaN by default) |
| `mesh.selection.rank(variable_name, *, pct)` | Rank each element's values along time, ties averaged |
| `mesh.selection.pad(*, mode, constant_values, **pad_width)` | Extend the time axis with a constant |

### Fits and trends

| Method | Description |
|--------|-------------|
| `mesh.selection.polyfit(deg, variable_name)` | Per-element polynomial fit along time (trend map) |
| `mesh.selection.curvefit(func, p0, variable_name, ...)` | Per-element fit of an arbitrary model along time |
| `mesh.selection.harmonic(variable_name, *, n_harmonics, period)` | Seasonal decomposition of each element |
| `mesh.selection.mann_kendall(variable_name, *, alpha)` | Mann-Kendall trend test with Sen's slope, per element |
| `mesh.selection.anomaly(variable_name, ...)` | Departure from the calendar group, as a z-score by default |

### Gaps in time

| Method | Description |
|--------|-------------|
| `mesh.selection.ffill(*, limit, dim)` | Forward-fill gaps |
| `mesh.selection.bfill(*, limit, dim)` | Back-fill gaps |
| `mesh.selection.interpolate_na(*, method, limit, use_coordinate, dim)` | Fill time gaps by interpolation |
| `mesh.selection.dropna(how, thresh, *, dim)` | Drop time steps without enough valid cells |

### Interpolate and calendars

| Method | Description |
|--------|-------------|
| `mesh.selection.interp(method, **coords)` | Interpolate onto new time stamps, in the spelling of xarray |
| `mesh.selection.interp_time(new_times, *, method, bounds)` | Interpolate every variable onto new time stamps |
| `mesh.selection.interp_like(other, method)` | Interpolate onto another dataset's time stamps |
| `mesh.selection.convert_calendar(calendar, *, align_on)` | Restamp the time axis onto another CF calendar |
| `mesh.selection.interp_calendar(target)` | Interpolate onto another dataset's stamps across calendars |

### Coordinates and dimensions

| Method | Description |
|--------|-------------|
| `mesh.selection.assign_coords(coords, **coords_kwargs)` | Replace the time stamps, keeping the values |
| `mesh.selection.set_coords(names)` | Mark variables as CF auxiliary coordinates |
| `mesh.selection.reset_coords(names)` | Turn auxiliary coordinates back into variables |
| `mesh.selection.rename_dims(dims, **dims_kwargs)` | Rename dimensions on every variable that has them |
| `mesh.selection.drop_dims(drop_dims, *, errors)` | Drop every variable that spans a dimension |
| `mesh.selection.update(other)` | Write the variables of another dataset into this one, in place |
| `mesh.selection.broadcast_equals(other)` | The same as `mesh.analysis.broadcast_equals` |

---

## `mesh.spatial`

Where the mesh is.

| Method | Description |
|--------|-------------|
| `mesh.spatial.crop(mask, touch, *, bbox, epsg)` | Crop to a polygon or a box |
| `mesh.spatial.to_crs(crs, *, to_epsg)` | Reproject the nodes; `to_epsg` is deprecated, use `crs` |
| `mesh.spatial.set_crs(crs, epsg)` | Give a mesh without a CRS one, in place, without reprojecting |
| `mesh.spatial.wrap_longitude()` | Move a 0/360 mesh to -180/180, keeping every face |
| `mesh.spatial.same_grid(other, *, compare_crs)` | Whether two meshes can be combined face by face |
| `mesh.spatial.regrid(target, *, method, variable_name)` | Regrid a variable onto another mesh |

---

## `mesh.terrain`

Derivatives of an elevation variable, a value per face.

| Method | Description |
|--------|-------------|
| `mesh.terrain.slope(units, variable_name)` | Per-face slope of a mesh DEM, degrees or radians |
| `mesh.terrain.aspect(variable_name)` | Per-face aspect, degrees clockwise from north |
| `mesh.terrain.hillshade(azimuth, altitude, variable_name)` | Shaded relief in 0–255 |

---

## `mesh.topology`

The mesh itself rather than the values on it.

| Method | Description |
|--------|-------------|
| `mesh.topology.exterior_edges()` | Boundary edge indices |
| `mesh.topology.exterior_faces()` | Face indices touching the boundary |
| `mesh.topology.bounding_polygon()` | Footprint of the mesh as one polygon, with its holes |
| `mesh.topology.connected_components()` | Label connected face components |
| `mesh.topology.sparse_adjacency(kind)` | Adjacency as a scipy sparse matrix |
| `mesh.topology.circumcenters()` | Circumcentre of each face (triangles) |
| `mesh.topology.aspect_ratios()` | Quality of each face, 1.0 being best (triangles) |
| `mesh.topology.active_mask(variable_name)` | Per-element active mask, or `None` |
| `mesh.topology.binary_dilation(variable_name, *, iterations, border_value, fixed)` | Grow a boolean face mask |
| `mesh.topology.binary_erosion(variable_name, *, iterations, border_value, fixed)` | Shrink a boolean face mask |

---

## `mesh.vector`

Features and tables with a geometry.

| Method | Description |
|--------|-------------|
| `mesh.vector.to_geodataframe(variable_name, location, ...)` | Table of the faces, nodes or edges, a row each |
| `mesh.vector.to_feature_collection(variable_name, location)` | Convert to a pyramids `FeatureCollection` |
| `mesh.vector.polygonize(variable_name, *, decimals)` | Dissolve faces of equal value into polygons |
| `mesh.vector.contour(fixed_levels, variable_name, *, interval, base, ...)` | Iso-lines, or filled bands between them |
| `mesh.vector.cluster(lower_bound, upper_bound, variable_name)` | Label connected faces whose values fall in a range |
| `mesh.vector.voronoi()` | Voronoi tessellation of the nodes, as a `scipy.spatial.Voronoi` |
| `mesh.vector.voronoi_polygons(*, clip)` | Voronoi cells of the nodes, as polygons |
| `mesh.vector.trace_streamlines(u, v, *, seeds, duration, step, rng, time_index)` | Paths through a steady flow |
| `mesh.vector.trace_particles(u, v, times, *, seeds, duration, ...)` | Paths through a flow that changes in time |

---

## `mesh.glyph`

Drawing, through cleopatra.

| Method | Description |
|--------|-------------|
| `mesh.glyph.plot(variable_name, ax, cmap, title, basemap, colorbar, points, ...)` | Plot a variable via cleopatra |
| `mesh.glyph.plot_outline(ax, basemap, **kwargs)` | Plot mesh wireframe |
| `mesh.glyph.plot_histogram(bins, variable_name, ax, **kwargs)` | Histogram of a variable's values |
| `mesh.glyph.plot_vector_field(u, v, *, kind, thin, time_index, ax, ...)` | Quiver / barbs field from two components |
| `mesh.glyph.animate(variable_name, *, interval, backend, **kwargs)` | Animate a temporal variable over its time axis |
| `mesh.glyph.to_image(variable_name, cell_size, cmap, method)` | Rasterise and colour-map to a PIL image |

---

## Deprecated names

These still work and warn.

| Name | Use |
|------|-----|
| `mesh.get_data(variable_name)` | `mesh[name]` |
| `mesh.data_variable_names` | `mesh.variable_names` |
| `mesh.time_values` | `mesh.time_stamp` |
| `mesh.n_layers` | `mesh.n_layer` |
| `mesh.n_layer_interfaces` | `mesh.n_layer_interface` |
| `mesh.sel_time(index)` | `mesh.selection.isel(time=index)` |
| `mesh.sel_time_range(start, stop)` | `mesh.selection.isel(time=slice(start, stop))` |
| `mesh.analysis.clip_values(lower, upper, variable_name)` | `mesh.analysis.clip` |
| `mesh.spatial.resample(freq, how, *, skipna, q)` | `mesh.selection.resample` |

`extract(x, y)` warns too: `mesh.analysis.sample` reads values at points.
