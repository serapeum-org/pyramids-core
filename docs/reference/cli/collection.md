# collection — temporal raster-stack (`DatasetCollection`) operations

Commands follow the `pyramids <domain> [<subsystem>] <verb>` convention. Run `pyramids collection --help` for the live
listing and `pyramids collection <subsystem> --help` for a subsystem. An unknown verb prints a *did you mean …?*
suggestion.

## Command tree

- `align` — align every timestep to a reference raster grid
- `animate` — animate the stack's rasters (alias of plot)
- `clip` — clamp every timestep's values to [lower, upper]
- `crop` — crop every timestep to a mask or bbox
- `info` — summarize a raster stack
- `merge` — mosaic every timestep into one raster
- `plot` — render the stack as an animation via cleopatra
- `reduce` — write a time reduction of a stack
- `reproject` — reproject every timestep to a target CRS
- `resample` — calendar-frequency time reduction (one raster per window)
- `analytics` …
  - `anomaly` — departure from a per-calendar-group climatology
  - `argmax` — index of the maximum over time
  - `argmin` — index of the minimum over time
  - `bfill` — back-fill gaps over time
  - `cumprod` — running product over time
  - `cumsum` — running sum over time
  - `cumulative-integrate` — running integral along the time axis
  - `diff` — n-th discrete difference over time
  - `differentiate` — derivative of values along the time axis
  - `dropna` — drop timesteps that carry gaps
  - `ffill` — forward-fill gaps over time
  - `harmonic` — harmonic (seasonal) decomposition per pixel
  - `idxmax` — time of the maximum per pixel
  - `idxmin` — time of the minimum per pixel
  - `integrate` — integral over the time axis
  - `interp` — interpolate the stack onto new numeric timestamps
  - `interpolate-na` — interpolate gaps along the time axis
  - `mann-kendall` — Mann-Kendall trend test with Sen's slope, per pixel
  - `pad` — pad the time axis with a constant
  - `polyfit` — per-pixel least-squares polynomial trend
  - `rank` — rank each pixel's values over time (ties averaged)
  - `rolling` — moving-window reduction over time
  - `rolling-exp` — exponentially weighted moving reduction over time
  - `shift` — shift timesteps by --periods
  - `weighted` — weighted reduction over the time axis
- `export` …
  - `cog` — write each timestep as its own COG
  - `file` — write every timestep to a directory
  - `kerchunk` — write a kerchunk reference JSON (NetCDF/HDF5 sources)
  - `netcdf` — write the (T,B,R,C) cube to a NetCDF file
  - `zarr` — write the (T,B,R,C) cube to a Zarr store
- `import` …
  - `point` — build a point-centred STAC cube (needs the [stac] extra + a live endpoint)
  - `stac` — build a cube from a saved STAC ItemCollection / item-list JSON file

## Core verbs

Reached directly as `pyramids collection <verb>`.

#### `pyramids collection align`

align every timestep to a reference raster grid

```text
pyramids collection align [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] --reference REFERENCE [--resampling RESAMPLING] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--reference` | **required** | reference raster whose grid to adopt |
| `--resampling` | optional | resampling method |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection animate`

animate the stack's rasters (alias of plot)

Renders the stack of timestep slices as an animation through cleopatra; the Agg backend is forced first so a
headless run never pops a GUI window. Identical to `plot` under the cross-class name.

```text
pyramids collection animate [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--band BAND] [--fps FPS] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination animation path (e.g. .gif) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--band` | optional | band to render (default: 0) |
| `--fps` | optional | frames per second (default: 2) |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection clip`

clamp every timestep's values to [lower, upper]

Each timestep runs the per-raster clamp, so a declared no-data cell survives rather than being
lifted to `--lower` (#1851, #1854).

```text
pyramids collection clip [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--lower LOWER] [--upper UPPER] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--lower` | optional | minimum allowed value |
| `--upper` | optional | maximum allowed value |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection crop`

crop every timestep to a mask or bbox

```text
pyramids collection crop [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT]
                         (--mask MASK | --bbox MINX MINY MAXX MAXY) [--epsg EPSG] [--no-touch] [--overwrite] glob
                         output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %Y.%m.%d), giving the stack a time axis |
| `--mask` | optional | raster whose footprint crops the stack |
| `--bbox` | optional | crop to this bounding box instead of a mask |
| `--epsg` | optional | CRS of --bbox (default: the stack's own CRS) |
| `--no-touch` | optional | with --bbox, leave out the cells that stick out of the box |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection info`

summarize a raster stack

`epsg`, `cell_size`, `rows` and `columns` are those of the first raster. `same_grid` says whether the others are on
its grid; it is `null` for `--source zarr`, as a store is already one cube. The verbs that combine the same cell of
every raster — `reduce`, `resample`, the `analytics` group, `export netcdf` and `export zarr` — refuse a stack that is
not on one grid, and one whose rasters differ in the number of bands or the data type. They compare the geotransform
more tightly than this field does, so read `same_grid` as a description of the rasters and not as a prediction of what
they will do: an origin a centimetre apart at a 500 km easting is reported as one grid and still refused, and a
rotation term of 1e-7 is reported as another grid and still accepted. The other verbs accept both. `merge`, `align`,
`reproject`, `crop`, `clip`, `export file` and `export cog` are made for rasters that differ. `export kerchunk`,
`plot` and `animate` do not check, so look at `same_grid` before you use them.

```text
pyramids collection info [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--json] glob
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--json` | optional | emit JSON |

#### `pyramids collection merge`

mosaic every timestep into one raster

```text
pyramids collection merge [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT]
                          [--method {first,last,min,max,sum,count,mean}] [--nodata NODATA]
                          [--bbox MINX MINY MAXX MAXY] [--bbox-crs BBOX_CRS] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %Y.%m.%d), giving the stack a time axis |
| `--method` | optional | overlap-resolution rule (default: last) (choices: `first`, `last`, `min`, `max`, `sum`, `count`, `mean`) |
| `--nodata` | optional | no-data value for the mosaic (default: inherit from the timesteps) |
| `--bbox` | optional | restrict the mosaic to this window |
| `--bbox-crs` | optional | CRS of --bbox (default: the mosaic's own CRS) |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection plot`

render the stack as an animation via cleopatra

Renders the stack of timestep slices as animation frames through cleopatra; the Agg backend is forced first so a
headless run never pops a GUI window.

```text
pyramids collection plot [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--band BAND] [--fps FPS] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination animation path (e.g. .gif) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--band` | optional | band to render (default: 0) |
| `--fps` | optional | frames per second (default: 2) |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection reduce`

write a time reduction of a stack

```text
pyramids collection reduce [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] --reduce {mean,sum,min,max,std,var} [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--reduce` | **required** | time-reduction function (choices: `mean`, `sum`, `min`, `max`, `std`, `var`) |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection reproject`

reproject every timestep to a target CRS

```text
pyramids collection reproject [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] --crs CRS [--resampling RESAMPLING] [--maintain-alignment] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--crs` | **required** | target CRS (EPSG code, WKT, PROJ4) |
| `--resampling` | optional | resampling method |
| `--maintain-alignment` | optional | keep the source grid alignment through the reprojection |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection resample`

calendar-frequency time reduction (one raster per window)

```text
pyramids collection resample [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] --freq FREQ [--op {mean,sum,min,max,std,var,median,quantile,percentile,mode,trend,sens_slope}] [--q Q] [--no-skipna] [--times TIMES] [--pattern PATTERN] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one raster per window) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--freq` | **required** | pandas offset alias, e.g. 1MS, 7D, 6h |
| `--op` | optional | reduction operation (choices: `mean`, `sum`, `min`, `max`, `std`, `var`, `median`, `quantile`, `percentile`, `mode`, `trend`, `sens_slope`) |
| `--q` | optional | level for --op percentile (0<q<=100) / quantile (0<q<=1) |
| `--no-skipna` | optional | propagate NaN instead of ignoring it within each window |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--pattern` | optional | per-window filename template with an {i} index placeholder |
| `--overwrite` | optional | replace the output if it already exists |

## Subsystem `collection analytics`

#### `pyramids collection analytics anomaly`

departure from a per-calendar-group climatology

```text
pyramids collection analytics anomaly [-h]
                                             [--source {files,zarr,archive}]
                                             [--member-glob MEMBER_GLOB]
                                             [--date-format DATE_FORMAT]
                                             [--driver DRIVER] [--overwrite]
                                             [--times TIMES]
                                             [--climatology {month,doy}]
                                             [--no-z]
                                             glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--climatology` | optional | grouping (choices: `month`, `doy`) |
| `--no-z` | optional | plain departure, not a z-score |

#### `pyramids collection analytics argmax`

index of the maximum over time

```text
pyramids collection analytics argmax [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--overwrite]
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection analytics argmin`

index of the minimum over time

```text
pyramids collection analytics argmin [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--overwrite]
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection analytics bfill`

back-fill gaps over time

```text
pyramids collection analytics bfill [-h]
                                           [--source {files,zarr,archive}]
                                           [--member-glob MEMBER_GLOB]
                                           [--date-format DATE_FORMAT]
                                           [--driver DRIVER] [--overwrite]
                                           [--limit LIMIT]
                                           glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--limit` | optional | maximum number of consecutive gaps to fill (default: no limit) |

#### `pyramids collection analytics cumprod`

running product over time

```text
pyramids collection analytics cumprod [-h]
                                             [--source {files,zarr,archive}]
                                             [--member-glob MEMBER_GLOB]
                                             [--date-format DATE_FORMAT]
                                             [--driver DRIVER] [--overwrite]
                                             [--no-skipna]
                                             glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--no-skipna` | optional | propagate NaN instead of ignoring it within the reduction |

#### `pyramids collection analytics cumsum`

running sum over time

```text
pyramids collection analytics cumsum [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--driver DRIVER] [--overwrite]
                                            [--no-skipna]
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--no-skipna` | optional | propagate NaN instead of ignoring it within the reduction |

#### `pyramids collection analytics cumulative-integrate`

running integral along the time axis

```text
pyramids collection analytics cumulative-integrate [-h]
                                                          [--source {files,zarr,archive}]
                                                          [--member-glob MEMBER_GLOB]
                                                          [--date-format DATE_FORMAT]
                                                          [--driver DRIVER]
                                                          [--overwrite]
                                                          [--times TIMES]
                                                          glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |

#### `pyramids collection analytics diff`

n-th discrete difference over time

```text
pyramids collection analytics diff [-h] [--source {files,zarr,archive}]
                                          [--member-glob MEMBER_GLOB]
                                          [--date-format DATE_FORMAT]
                                          [--driver DRIVER] [--overwrite]
                                          [--n N]
                                          glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--n` | optional | difference order (>= 1) |

#### `pyramids collection analytics differentiate`

derivative of values along the time axis

```text
pyramids collection analytics differentiate [-h]
                                                   [--source {files,zarr,archive}]
                                                   [--member-glob MEMBER_GLOB]
                                                   [--date-format DATE_FORMAT]
                                                   [--driver DRIVER]
                                                   [--overwrite]
                                                   [--times TIMES]
                                                   glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |

#### `pyramids collection analytics dropna`

drop timesteps that carry gaps

```text
pyramids collection analytics dropna [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--driver DRIVER] [--overwrite]
                                            [--how {any,all}]
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--how` | optional | drop if any/all cells are gaps (choices: `any`, `all`) |

#### `pyramids collection analytics ffill`

forward-fill gaps over time

```text
pyramids collection analytics ffill [-h]
                                           [--source {files,zarr,archive}]
                                           [--member-glob MEMBER_GLOB]
                                           [--date-format DATE_FORMAT]
                                           [--driver DRIVER] [--overwrite]
                                           [--limit LIMIT]
                                           glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--limit` | optional | maximum number of consecutive gaps to fill (default: no limit) |

#### `pyramids collection analytics harmonic`

harmonic (seasonal) decomposition per pixel

```text
pyramids collection analytics harmonic [-h]
                                              [--source {files,zarr,archive}]
                                              [--member-glob MEMBER_GLOB]
                                              [--date-format DATE_FORMAT]
                                              [--overwrite] [--times TIMES]
                                              [--n-harmonics N_HARMONICS]
                                              [--period PERIOD]
                                              glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--n-harmonics` | optional | harmonics K (>=1) |
| `--period` | optional | fundamental period in days (default: 365.25) |

#### `pyramids collection analytics idxmax`

time of the maximum per pixel

```text
pyramids collection analytics idxmax [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--overwrite] [--times TIMES]
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |

#### `pyramids collection analytics idxmin`

time of the minimum per pixel

```text
pyramids collection analytics idxmin [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--overwrite] [--times TIMES]
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |

#### `pyramids collection analytics integrate`

integral over the time axis

```text
pyramids collection analytics integrate [-h]
                                               [--source {files,zarr,archive}]
                                               [--member-glob MEMBER_GLOB]
                                               [--date-format DATE_FORMAT]
                                               [--overwrite] [--times TIMES]
                                               glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |

#### `pyramids collection analytics interp`

interpolate the stack onto new numeric timestamps

```text
pyramids collection analytics interp [-h]
                                            [--source {files,zarr,archive}]
                                            [--member-glob MEMBER_GLOB]
                                            [--date-format DATE_FORMAT]
                                            [--driver DRIVER] [--overwrite]
                                            [--times TIMES]
                                            --new-times NEW_TIMES
                                            glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--new-times` | **required** | comma-separated numeric target times to interpolate onto |

#### `pyramids collection analytics interpolate-na`

interpolate gaps along the time axis

```text
pyramids collection analytics interpolate-na [-h]
                                                    [--source {files,zarr,archive}]
                                                    [--member-glob MEMBER_GLOB]
                                                    [--date-format DATE_FORMAT]
                                                    [--driver DRIVER]
                                                    [--overwrite]
                                                    [--times TIMES]
                                                    [--method METHOD]
                                                    [--limit LIMIT]
                                                    glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--method` | optional | interpolation method |
| `--limit` | optional | maximum number of consecutive gaps to fill (default: no limit) |

#### `pyramids collection analytics mann-kendall`

Mann-Kendall trend test with Sen's slope, per pixel

```text
pyramids collection analytics mann-kendall [-h]
                                                  [--source {files,zarr,archive}]
                                                  [--member-glob MEMBER_GLOB]
                                                  [--date-format DATE_FORMAT]
                                                  [--overwrite]
                                                  [--times TIMES]
                                                  [--alpha ALPHA]
                                                  glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--alpha` | optional | two-sided significance level (default: 0.05) |

#### `pyramids collection analytics pad`

pad the time axis with a constant

```text
pyramids collection analytics pad [-h] [--source {files,zarr,archive}]
                                         [--member-glob MEMBER_GLOB]
                                         [--date-format DATE_FORMAT]
                                         [--driver DRIVER] [--overwrite]
                                         [--before BEFORE] [--after AFTER]
                                         [--constant-values CONSTANT_VALUES]
                                         glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--before` | optional | steps to prepend |
| `--after` | optional | steps to append |
| `--constant-values` | optional | fill value for the padding |

#### `pyramids collection analytics polyfit`

per-pixel least-squares polynomial trend

```text
pyramids collection analytics polyfit [-h]
                                             [--source {files,zarr,archive}]
                                             [--member-glob MEMBER_GLOB]
                                             [--date-format DATE_FORMAT]
                                             [--overwrite] [--times TIMES]
                                             --deg DEG
                                             glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--times` | optional | comma-separated timestamps, one per timestep (default: the stack's own time axis) |
| `--deg` | **required** | polynomial degree (>= 0) |

#### `pyramids collection analytics rank`

rank each pixel's values over time (ties averaged)

```text
pyramids collection analytics rank [-h] [--source {files,zarr,archive}]
                                          [--member-glob MEMBER_GLOB]
                                          [--date-format DATE_FORMAT]
                                          [--driver DRIVER] [--overwrite]
                                          [--pct]
                                          glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--pct` | optional | ranks as percentiles in [0, 1] |

#### `pyramids collection analytics rolling`

moving-window reduction over time

```text
pyramids collection analytics rolling [-h]
                                             [--source {files,zarr,archive}]
                                             [--member-glob MEMBER_GLOB]
                                             [--date-format DATE_FORMAT]
                                             [--driver DRIVER] [--overwrite]
                                             --window WINDOW [--how HOW]
                                             [--center]
                                             [--min-periods MIN_PERIODS]
                                             glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--window` | **required** | window length in steps |
| `--how` | optional | reduction to apply (mean, sum, min, max, std, median, ...) |
| `--center` | optional | center the window |
| `--min-periods` | optional | min valid steps |

#### `pyramids collection analytics rolling-exp`

exponentially weighted moving reduction over time

```text
pyramids collection analytics rolling-exp [-h]
                                                 [--source {files,zarr,archive}]
                                                 [--member-glob MEMBER_GLOB]
                                                 [--date-format DATE_FORMAT]
                                                 [--driver DRIVER]
                                                 [--overwrite] --alpha ALPHA
                                                 [--how HOW]
                                                 glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--alpha` | **required** | smoothing factor in (0, 1] |
| `--how` | optional | reduction to apply (mean, sum, min, max, std, median, ...) |

#### `pyramids collection analytics shift`

shift timesteps by --periods

```text
pyramids collection analytics shift [-h]
                                           [--source {files,zarr,archive}]
                                           [--member-glob MEMBER_GLOB]
                                           [--date-format DATE_FORMAT]
                                           [--driver DRIVER] [--overwrite]
                                           [--periods PERIODS]
                                           [--fill-value FILL_VALUE]
                                           glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--overwrite` | optional | replace the output if it already exists |
| `--periods` | optional | steps to shift |
| `--fill-value` | optional | value for the vacated steps |

#### `pyramids collection analytics weighted`

weighted reduction over the time axis

```text
pyramids collection analytics weighted [-h]
                                              [--source {files,zarr,archive}]
                                              [--member-glob MEMBER_GLOB]
                                              [--date-format DATE_FORMAT]
                                              [--overwrite] --weights WEIGHTS
                                              [--how HOW]
                                              glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--overwrite` | optional | replace the output if it already exists |
| `--weights` | **required** | comma-separated weight per timestep |
| `--how` | optional | reduction to apply (mean, sum, min, max, std, median, ...) |

## Subsystem `collection export`

Write the data out to a file or format.

#### `pyramids collection export cog`

write each timestep as its own COG

```text
pyramids collection export cog [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--pattern PATTERN] [--name NAME] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one COG per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--pattern` | optional | per-slice filename template with {name} and {i} placeholders |
| `--name` | optional | replacement for the {name} placeholder |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection export file`

write every timestep to a directory

```text
pyramids collection export file [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--driver DRIVER] [--band BAND] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination directory (one file per timestep) |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--driver` | optional | output driver / catalog key (default: geotiff) |
| `--band` | optional | band to write for single-band drivers (ignored by GeoTIFF) |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection export kerchunk`

write a kerchunk reference JSON (NetCDF/HDF5 sources)

```text
pyramids collection export kerchunk [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--concat-dim CONCAT_DIM] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination kerchunk reference JSON path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--concat-dim` | optional | name of the concatenation dimension (default: time) |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection export netcdf`

write the (T,B,R,C) cube to a NetCDF file

```text
pyramids collection export netcdf [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--time-dim TIME_DIM] [--no-var-per-band] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination NetCDF path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--time-dim` | optional | name of the time dimension |
| `--no-var-per-band` | optional | write one variable for all bands instead of one variable per band |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection export zarr`

write the (T,B,R,C) cube to a Zarr store

```text
pyramids collection export zarr [-h] [--source {files,zarr,archive}] [--member-glob MEMBER_GLOB] [--date-format DATE_FORMAT] [--mode MODE] [--overwrite] glob output
```

| argument | | description |
|---|---|---|
| `glob` | required | glob (quote it) or directory of co-registered rasters; with --source zarr it is a Zarr store path, and with --source archive a zip/tar path |
| `output` | required | destination Zarr store path |

| option | | description |
|---|---|---|
| `--source` | optional | how to open the stack: 'files' (default, glob/dir), 'zarr' store, or 'archive' (zip/tar) (choices: `files`, `zarr`, `archive`) |
| `--member-glob` | optional | with --source archive: glob selecting members inside the archive |
| `--date-format` | optional | with --source files: strptime format to parse each file's timestamp from its name (e.g. %%Y.%%m.%%d), giving the stack a time axis |
| `--mode` | optional | Zarr write mode (default: w) |
| `--overwrite` | optional | replace the output if it already exists |

## Subsystem `collection import`

Read / construct the data from another source.

#### `pyramids collection import point`

build a point-centred STAC cube (needs the [stac] extra + a live endpoint)

```text
pyramids collection import point [-h] --lat LAT --lon LON --collection COLLECTION --bands BANDS --start START --end END --edge-size EDGE_SIZE --resolution RESOLUTION [--units {px,m}] [--stac STAC] [--query QUERY] [--no-align] [--overwrite] output
```

| argument | | description |
|---|---|---|
| `output` | required | destination NetCDF cube path |

| option | | description |
|---|---|---|
| `--lat` | **required** | centre latitude (EPSG:4326) |
| `--lon` | **required** | centre longitude (EPSG:4326) |
| `--collection` | **required** | STAC collection id to search |
| `--bands` | **required** | asset key, or comma-separated keys for a band axis |
| `--start` | **required** | search start (YYYY-MM-DD / RFC 3339) |
| `--end` | **required** | search end (YYYY-MM-DD / RFC 3339) |
| `--edge-size` | **required** | cube side length, in pixels (--units px) or metres (--units m) |
| `--resolution` | **required** | pixel size in metres |
| `--units` | optional | unit of --edge-size (default: px) (choices: `px`, `m`) |
| `--stac` | optional | STAC API root URL. The default (Planetary Computer) needs a request signer, which is Python-only, so point this at an unauthenticated STAC root to use it from the CLI |
| `--query` | optional | STAC query-extension filter, as a JSON string |
| `--no-align` | optional | skip the multi-asset resolution alignment |
| `--overwrite` | optional | replace the output if it already exists |

#### `pyramids collection import stac`

build a cube from a saved STAC ItemCollection / item-list JSON file

```text
pyramids collection import stac [-h] --asset ASSET [--bbox MINX MINY MAXX MAXY] [--max-items MAX_ITEMS] [--groupby GROUPBY] [--overwrite] items output
```

| argument | | description |
|---|---|---|
| `items` | required | path to a STAC ItemCollection / item-list JSON file |
| `output` | required | destination NetCDF cube path |

| option | | description |
|---|---|---|
| `--asset` | **required** | asset key, or comma-separated keys for a band axis |
| `--bbox` | optional | lon/lat (EPSG:4326) item filter: drop items whose footprint misses it |
| `--max-items` | optional | cap the number of items consumed (after --bbox filtering) |
| `--groupby` | optional | collapse items into timesteps: solar_day, id, time, or an item property key |
| `--overwrite` | optional | replace the output if it already exists |
