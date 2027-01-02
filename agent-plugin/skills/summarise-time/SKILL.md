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
- **Look for the package `pyramids-lazy` before anything else.** `pyramids collection resample` and `pyramids collection
  reduce` need it, and the steps before them do not. `pyramids plugins list` has to name `lazy`. If it does not, use the
  `install-pyramids` skill for it, and do not summarise the files in another way.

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
pyramids collection info "FOLDER/*.tif" --json
pyramids raster advanced same-grid FIRST FILE
```

- **Give the files as a pattern in quotes,** not as a folder.
- **All files need the same grid and CRS, and nothing warns if they differ.** `collection info` shows the grid of the
  first file only. Run `same-grid` for the first file and every other one. If it prints `false`, use the
  `crop-and-reproject` skill first.
- **Take the dates from the names** with `--date-format FORMAT`, in the codes of Python's `strptime`, for the date
  alone:

| Name | `FORMAT` |
|---|---|
| `rain_2022-06-29.tif` | `%Y-%m-%d` |
| `rain_20220629.tif` | `%Y%m%d` |
| `rain_2022-06.tif` | `%Y-%m` |
| `rain_20221105120000.tif` | `%Y%m%d%H%M%S` |

- **If a name has two dates, the first one is taken.**
- **An error says that it matched no date** when the date is a part of a longer number, or has the name of a month.
  Then, and when the second date is the right one, leave `--date-format` out. Give `pyramids collection resample` one
  date for each file in `--times`, such as `2022-06-29,2022-06-30`, in the order of the names.
- Compare the first and the last date with the names of those files.
- **Count the files of each period.** A month with missing days is summarised from the days that are there, and nothing
  warns.

## 3. Look for gaps that the files do not name

**Both commands below leave out NaN and the `no_data_value` of each file.** Any other number that stands for "no data"
is counted as a value, and nothing warns: 1 mm on one day and -9999 on the next give a sum of -9998. So look at one file
first:

```bash
pyramids raster info FILE --json
pyramids raster stats FILE --exact --json
```

- **`min` and `max` are believable:** the files need no copy.
- **One of them is not,** such as -9999: it is a gap that the file does not name. Write a copy of every file to a new
  folder, and summarise the copies. `VALUE` is that number, with all its digits. `NEW` is the `no_data_value` of the
  file, or `VALUE` again if it has none:

```bash
pyramids raster change-no-data INPUT COPY --old-value=VALUE --new-value=NEW
```

- **Always give both with the `=`.** Without `--old-value`, the cells keep their old number.
- **Check a copy** with `pyramids raster count-domain-cells COPY --json`: `count` is now the number of cells with a real
  value. `pyramids raster stats` cannot check it, because it can give the numbers of the input.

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
- **For a `sum`, add `--no-skipna` to `resample`.** Then a cell with a gap in the period stays empty. Without it, only
  the days with a value are added, so the total is too low. A cell that never has data is empty either way. `reduce` has
  no such option. For a sum of the whole stack, use `resample` with a period that covers it, such as `--freq 100YS`.
- An output folder that is not empty stops the command.

## 5. Check and report

Use the `inspect-data` skill on the results. Then tell the user:

- the files, and the period that each one stands for;
- how you summarised, and the unit. A sum of mm per day is in mm;
- **every period that is not complete,** with its number of time steps. Do not present it as a full month or year;
- how many cells have no value, and why. The smallest value shows a mistake: a rainfall total is never below 0;
- where the copies of step 3 are, if you made any, and that they can be deleted;
- the command, so that they can run it again.
