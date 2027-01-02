---
name: extract-values
description: Get numbers out of a raster, as statistics for each polygon (zonal statistics), or as the values at points,
  stations or coordinates. Use when the user asks for the mean, sum, minimum or maximum inside polygons such as
  catchments or districts, or for the value of a raster at a place. Not for the statistics of a whole raster, and not
  for monthly or yearly values.
---

# Extract values from a raster

- If `pyramids` is not found, use the `install-pyramids` skill.
- Take the options of a command from its `--help`, never from memory.
- Ask before you replace a file. Add `--overwrite` only after the user agreed.

## 1. Look at the inputs

Use the `inspect-data` skill on the raster and on the polygons or points. Note the CRS of each, whether their boxes
overlap, and the no-data value of the raster.

## 2. Pick the command

| The user wants | Command |
|---|---|
| Statistics for each polygon | `pyramids raster zonal-stats RASTER POLYGONS --stats STATS --output TABLE` |
| The values at coordinates | `pyramids raster sample RASTER --points "X,Y;X,Y" --json` |
| A value for each band at the features of a file | `pyramids raster extract-series RASTER TABLE --features FILE` |

`TABLE` is a CSV file. Without `--output`, `zonal-stats` prints the table, and `--json` makes it JSON.

## 3. Know what the numbers mean

- **`--stats` gives only the mean unless you name more.** Always add `count`, the number of cells behind each
  statistic.
- **A polygon with few cells gives a weak statistic.** With a `count` of 1, the mean is the value of one cell. Name
  those polygons in your answer.
- **The rows are in the order of the features in the file,** numbered from 0 in `zonal-stats`, and called `zone_0` or
  `station_0` in `extract-series`. They do not have the names from the file. `pyramids vector info FILE` lists its
  columns, so say which row is which feature if the user needs names.
- **Polygons in another CRS than the raster are fine.**
- **`--points` is in the CRS of the raster.** A point outside the raster, or given in other coordinates such as
  longitude and latitude, returns the no-data value and no error. Check the points against `bounds` first, and treat a
  result that equals the no-data value as "no value here".
- **For polygons, `extract-series` takes the mean.** `--reducer` changes that.

## 4. Report

Tell the user the numbers, the unit if the file or the user gave one, and the number of cells behind each statistic.
Say which polygons have few cells or none, and which points have no value. Give the path of the table, and the
command, so that they can run it again.
