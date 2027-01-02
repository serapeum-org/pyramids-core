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
- **`--date-format` says how the date is written in the file names,** in the codes of Python's `strptime`, without the
  rest of the name. Look at one name first. Without it, `time` is `null`.
- **It only finds a year, month and day with one character between them,** such as `2022-06-29` or `2022.06.29`. For
  other names, such as `20220629` or `2022-06`, it stops with `matched no date`. Then leave it out, and give
  `pyramids collection resample` one date for each file in `--times`, such as `2022-06-29,2022-06-30`. The files are
  taken in the order of their names.
- `time` lists the date of every file. **Count the files of each period.** A month with missing days is summarised from
  the days that are there, and nothing warns.
- All files need the same grid. If they differ, use the `crop-and-reproject` skill first.

## 3. Turn the gaps into NaN

**Both commands below count a no-data number, such as -9999, as a value, and nothing warns.** A cell with 1 mm on one
day and no data on the next gets a sum of -9998. Only NaN is skipped. So look at one file of the stack first:

```bash
pyramids raster info FILE --json
pyramids raster count-domain-cells FILE --json
```

- **`no_data_value` is a number:** write a copy of every file to a new folder, and summarise the copies. `VALUE` is that
  number, with all its digits:

```bash
pyramids raster change-no-data INPUT COPY --old-value=VALUE --new-value nan
```

- **Always give `--old-value`, with the `=`.** Without it, the cells keep their old number.
- **`dtype` is a whole number, such as `int16`:** it cannot hold NaN. Write the file as decimal numbers first, with
  `pyramids raster advanced translate INPUT COPY --output-type float32`.
- **`no_data_value` is `null`:** the files need no copy.
- In a copy, `count` has to be the same as in its input.

## 4. Summarise

```bash
pyramids collection resample "FOLDER/*.tif" OUTPUT_FOLDER --freq FREQ --op HOW --date-format FORMAT
pyramids collection reduce "FOLDER/*.tif" OUTPUT --reduce HOW
```

- **`resample` writes one raster for each period** into a folder: `window_0000.tif`, `window_0001.tif` and so on. It
  prints the first date of each. `--pattern` gives them other names.
- **`--freq` is a pandas offset.** `1MS` is a month and `1YS` is a year, both from their first day. `7D` is seven days
  from the first date, which is not a calendar week. `M` alone is refused.
- **`reduce` writes one raster** for the whole stack, and needs no dates.
- **For a `sum`, add `--no-skipna` to `resample`.** Then a cell with a gap in the period stays empty. Without it, the
  gap counts as 0, so the total is too low, and a cell that never has data gets 0. `reduce` has no such option. For a
  sum of the whole stack, use `resample` with a period that covers it, such as `--freq 100YS`.
- An output folder that is not empty stops the command.

## 5. Check and report

Use the `inspect-data` skill on the results. Then tell the user:

- the files, and the period that each one stands for;
- how you summarised, and the unit. A sum of mm per day is in mm;
- **every period that is not complete,** with its number of time steps. Do not present it as a full month or year;
- how many cells have no value, and why. The smallest value shows a mistake: a rainfall total is never below 0;
- the command, so that they can run it again.
