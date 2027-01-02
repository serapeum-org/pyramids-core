---
name: convert-data
description: Change the format of a raster or vector file, make a Cloud Optimized GeoTIFF (COG), or take one variable
  out of a NetCDF file as a GeoTIFF. Use when the user wants to convert, export or save a file as GeoTIFF, COG, ASCII
  grid, NetCDF, GeoPackage, shapefile or GeoJSON. Not for changing the CRS, the cell size or the area.
---

# Convert a file

- If `pyramids` is not found, use the `install-pyramids` skill.
- Take the options of a command from its `--help`, never from memory.
- Ask before you replace a file. Add `--overwrite` only after the user agreed.

## 1. Look at the input

Use the `inspect-data` skill. Note the CRS, the data type, the no-data value and the number of cells with data, to
compare them with the result.

## 2. Convert

| The user wants | Command |
|---|---|
| A raster in another format | `pyramids raster convert INPUT OUTPUT` |
| A Cloud Optimized GeoTIFF | `pyramids raster cog create INPUT OUTPUT` |
| One variable of a NetCDF file as a GeoTIFF | `pyramids nc extract INPUT OUTPUT --var NAME` |
| A vector in another format | `pyramids vector convert INPUT OUTPUT` |

- **The format comes from the ending of the output name.** `--driver` names it where the ending is not enough.
- `pyramids nc list-vars INPUT` lists the names for `--var`. A variable with more than two dimensions becomes one band
  for each step of the others, such as time and level.
- `pyramids raster cog validate OUTPUT` says whether a file is a valid COG.

## 3. Ask first when the format loses something

| Output | What it cannot keep |
|---|---|
| ASCII grid, `.asc` | The CRS. The result has no `epsg` |
| PNG, and other image formats | Decimal numbers and large values. They are cut, and the command only warns |
| Shapefile, `.shp` | Column names longer than 10 characters. They are cut |
| GeoPackage, `.gpkg` | A column called `fid`. It becomes the key of the table |

Name what would be lost, and offer a format that keeps it, such as GeoTIFF or GeoPackage.

## 4. Check and report

Use the `inspect-data` skill on the result, and compare it with the input:

- the CRS, the rows, the columns and the cell size;
- the number of cells with data, and the smallest and largest value;
- the no-data value. After `pyramids nc extract` it can be `null`, and then missing cells count as values.

Tell the user where the result is, what differs from the input, and the command, so that they can run it again.
