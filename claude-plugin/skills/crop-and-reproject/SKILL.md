---
name: crop-and-reproject
description: Cut a raster or vector file to an area, change its CRS or its cell size, put it on the grid of another
  raster, or merge several rasters into one. Use when the user wants to crop, clip, cut, mask, subset, reproject, warp,
  resample, align or mosaic GIS data, such as "clip the elevation to the catchment" or "reproject it to UTM". Not for
  limiting values to a range, and not for statistics.
---

# Crop, reproject, resample, align and merge

- If `pyramids` is not found, use the `install-pyramids` skill.
- Take the options of a command from its `--help`, never from memory.
- Ask before you replace a file. Add `--overwrite` only after the user agreed.

## 1. Pick the command

**"Clip" means two things.** `pyramids raster clip` limits the *values* to a range. To cut a raster to an *area*, use
`pyramids raster crop`. For a vector, `pyramids vector clip` does cut to an area.

| The user wants | Command |
|---|---|
| A raster cut to polygons | `pyramids raster crop INPUT OUTPUT --vector POLYGONS` |
| A raster cut to a box | `pyramids raster crop INPUT OUTPUT --bbox WEST SOUTH EAST NORTH` |
| A vector cut to polygons | `pyramids vector clip INPUT OUTPUT --mask POLYGONS` |
| Another CRS | `pyramids raster reproject INPUT OUTPUT --crs CRS`, or `pyramids vector reproject` |
| Another cell size | `pyramids raster resample INPUT OUTPUT --cell-size SIZE` |
| The grid of another raster | `pyramids raster align INPUT REFERENCE OUTPUT` |
| Several rasters in one | `pyramids raster merge INPUT INPUT OUTPUT` |

A NetCDF file and a folder of rasters have their own `crop` and `reproject`: see `pyramids nc --help` and
`pyramids collection --help`. `pyramids collection resample` is not one of them, because it works in time.

## 2. Look before you run

Use the `inspect-data` skill on every input, and compare their CRSs and boxes.

- **The area and the raster may hardly overlap.** Say so before you cut, and again after.
- **`--bbox` is in the CRS of the raster,** not in longitude and latitude. A box in other coordinates stops with
  `does not intersect the raster extent`.
- **Polygons in another CRS than the raster are fine.** A file of points is not: `Cutline not of polygon type`.
- **A cell is kept when its centre is inside the polygon,** and `pyramids raster crop` has no option to keep every cell
  that the polygon touches. Say so when the polygon is only a few cells wide.
- **A file without a CRS,** with `epsg` as `null`: ask which CRS it has. Do not guess, and do not go on without it.
- **"UTM" is not one CRS.** Take the zone from the longitude of the middle of the data, and tell the user its EPSG
  code.
- **Merge** only rasters with the same CRS and cell size.

## 3. Choose how to resample

`reproject`, `resample` and `align` all take `--resampling`. **Without it, each new cell gets the value of the nearest
old cell.** That is right for classes, such as land cover, and often wrong for measured values, such as elevation or
temperature. So:

- If the user named a method, use it.
- If the data are classes, keep the default, and say so.
- Otherwise ask, or choose from [the resampling guide](references/resampling.md) and say which method you took and
  why.

## 4. Check and report

A command that ends without an error can still give a useless result. After every step:

```bash
pyramids raster info OUTPUT --json
pyramids raster count-domain-cells OUTPUT --json
```

For a vector, use `pyramids vector info OUTPUT --json` and look at `features`. Then tell the user:

- where the result is, with its CRS, its box, its rows and columns, and its cell size;
- how many cells have data. **Say it plainly when the result has only a few cells, or none with data.** A crop to a
  polygon that covers one cell writes a raster of 1 x 1 cells, without a warning;
- the command, so that they can run it again.

The input files stay as they are.
