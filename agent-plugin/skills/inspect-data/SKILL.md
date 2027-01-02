---
name: inspect-data
description: Say what is in a raster, vector or NetCDF file that the user already has, such as its CRS, extent, grid,
  bands, variables, no-data value and value range, and whether these look right. Use for GeoTIFF, COG, NetCDF, GeoJSON,
  shapefile, GeoPackage and other GIS files, also to compare two files or to find out why a file looks empty. Not for
  downloading data, and not for plots.
---

# Inspect a file

- If `pyramids` is not found, use the `install-pyramids` skill.
- Take the options of a command from its `--help`, never from memory.

## 1. Read what the file says about itself

Run the command for the kind of file:

```bash
pyramids raster info data.tif --json
pyramids vector info area.geojson --json
pyramids nc info data.nc --json
```

- **A raster** gives `epsg`, `rows`, `columns`, `cell_size`, `dtype`, `no_data_value`, and `bounds` as west, south,
  east, north in the CRS of the file.
- **A vector** gives `features`, `geometry_types`, `epsg`, `columns` and `bounds`.
- **A NetCDF file** gives `variables`, `dimensions`, the time range, and `bounds` around all variables together. `bounds`
  is `null` if none of them can be placed on the map. `pyramids nc info data.nc --full` prints every variable with its
  dimensions. To see the extent, the grid or the values of one variable, write it to a raster first and inspect that:

```bash
pyramids nc extract data.nc variable.tif --var NAME
```

`not recognized as being in a supported file format` means that the command is for another kind of file.

## 2. Look at the values

```bash
pyramids raster stats data.tif --exact --json
pyramids raster count-domain-cells data.tif --json
```

- **`--exact` reads every cell, unless the file has saved statistics.** Then it returns those, even if the cells were
  changed later. If the `.aux.xml` next to the raster is older than the raster, say that the numbers can be old. Without
  `--exact`, GDAL can take the values from overviews.
- `count` is the number of cells with data. Compare it with `rows` times `columns`.
- `pyramids raster stats` and `pyramids raster histogram` save their result in a file next to the raster, with
  `.aux.xml` added to its name. Tell the user that it is there.
- `pyramids raster data-extent` gives the box around the cells with data, which can be smaller than `bounds`.

## 3. Compare two files

Compare `epsg` first. In different CRSs, the boxes cannot be compared directly, so get both in one CRS:

```bash
pyramids raster bounds data.tif --crs 4326 --json
pyramids vector bounds area.geojson --crs 4326 --json
```

Then say how much of one box is inside the other. Two files can overlap in a corner only.

## 4. Report

Answer the question, and say what does not look right:

- **`epsg` is `null`:** the file has no CRS. Say so, and ask which one it has, unless the box is clearly in longitude
  and latitude.
- **`no_data_value` is `null`:** the file names no such value, or the value is NaN. If `count` is smaller than `rows`
  times `columns`, the missing cells are NaN, which is fine. If not, missing cells cannot be told from real values.
- **The box does not fit the place,** or the cell size does not fit the unit of the CRS.
- **`min` and `max`** are not believable for the quantity, or no cell has data.

Do not change the file, and do not plot or analyse it unless the user asked for that. An error is one line on stderr
that starts with `error:`, with the exit code 1. A wrong command or option prints the usage, with the exit code 2.
