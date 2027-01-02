---
name: summarise-time
description: Make weekly, monthly or yearly values, or one value for the whole period, from a stack of rasters with a
  date in their file names, as a sum, mean, minimum or maximum. Use when the user wants to aggregate or resample
  GeoTIFFs in time, such as monthly rainfall totals from daily files or the mean of many years. Not for another cell
  size, not for statistics over an area, and not for plots.
---

# Summarise a stack of rasters over time

- If `pyramids` is not found, use the `install-pyramids` skill.
- Take the options of a command from its `--help`, never from memory.
- Ask before you replace a file. Add `--overwrite` only after the user agreed.
- These commands need the package `pyramids-lazy`. Without it they stop with `require the pyramids-lazy backend`. Then
  use the `install-pyramids` skill for it, and do not summarise the files in another way.

## 1. Settle what to make

You need the **files**, the **period** and **how** to summarise. If the user did not say how, take it from the
quantity, and tell them:

| Quantity | How |
|---|---|
| An amount per time step, such as rainfall in mm per day | `sum` |
| A state, such as temperature, soil moisture or a vegetation index | `mean` |
| A rate, such as mm per hour | `mean`, which is again a rate. For a total, multiply by the length of the period |
| The hottest, coldest or wettest value | `max` or `min` |

Ask for the unit if you cannot tell it from the files.

## 2. Look at the stack

```bash
pyramids collection info "FOLDER/*.tif" --date-format FORMAT --json
```

- **Give the files as a pattern in quotes,** not as a folder.
- **`--date-format` says how the date is written in the file names,** in the codes of Python's `strptime`. Take it from
  the names: look at one of them first. Without it, `time` is `null`, and the stack has no dates to summarise by.
- `time` lists the date of every file. **Count the files of each period.** A month with missing days is summarised from
  the days that are there, and nothing warns.
- All files need the same grid. If they differ, use the `crop-and-reproject` skill first.

## 3. Summarise

```bash
pyramids collection resample "FOLDER/*.tif" OUTPUT_FOLDER --freq FREQ --op HOW --date-format FORMAT
pyramids collection reduce "FOLDER/*.tif" OUTPUT --reduce HOW
```

- **`resample` writes one raster for each period** into a folder: `window_0000.tif`, `window_0001.tif` and so on. It
  prints the first date of each. `--pattern` gives them other names.
- **`--freq` is a pandas offset.** `1MS` is a month and `1YS` is a year, both from their first day. `7D` is seven days
  from the first date, which is not a calendar week. `M` alone is refused.
- **`reduce` writes one raster** for the whole stack, and needs no dates.
- An output folder that is not empty stops the command.

## 4. Check and report

Use the `inspect-data` skill on the results. Then tell the user:

- the files, and the period that each one stands for;
- how you summarised, and the unit. A sum of mm per day is in mm;
- **every period that is not complete,** with its number of time steps. Do not present it as a full month or year;
- the command, so that they can run it again.
