# Resampling guide

`pyramids raster reproject`, `pyramids raster resample` and `pyramids raster align` compute the new cells from the old
ones. `--resampling` says how. A wrong name stops the command, and the message lists every method of this version.

## Choose by the kind of data

| The data | To finer cells, or to another CRS | To coarser cells |
|---|---|---|
| Classes and codes, such as land cover, soil types, masks and ids | `nearest` | `mode`, the most frequent class |
| Measured values, such as elevation, temperature and rain in mm | `bilinear` | `average` |
| Amounts per cell, such as people or volumes | Not by resampling, see below | `sum` |

## What goes wrong

- **`bilinear`, `cubic` or `average` on classes** make values that are no class, such as 2.5 between the classes 2 and
  3.
- **`cubic`, `cubic_spline` and `lanczos` can leave the range of the input.** A raster from 0 to 88 got a minimum of
  -6.3 with `cubic`. Do not use them for values that cannot be negative, such as rain, unless the user asks for them.
- **`nearest` to coarser cells** takes one old cell for each new one and drops the rest. Peaks are lost or kept by
  chance.
- **Amounts per cell to finer cells:** `nearest` and `bilinear` copy or blend the values, so the total grows. Divide
  by the number of new cells in an old one afterwards, or ask the user what they need.
- **A step from metres to degrees, or back,** changes the shape of the cells. Check the new cell size in the result.

## After resampling

Compare the smallest and largest value with the input. With `nearest` and `mode`, both stay inside the old range. With
`average`, the largest value goes down. With `sum` to coarser cells, it goes up.
