# Migration guide

This guide helps downstream packages that depend on `pyramids` migrate across breaking changes. It is
organized by **subpackage**, and under each subpackage by the **release that introduced the changes**.

`isinstance(x, NetCDF)` kept working throughout every release so far, so most code needed no change — with one
exception, the `NetCDF` / `Container` rename under **netcdf → unreleased**, where `NetCDF` is repurposed to mean
the container only. Everything below either emits a `DeprecationWarning` (discoverable with the command in the
next section) or is a hard behavior change (called out explicitly).

## Finding what affects you (one command)

Run your own test suite against the new `pyramids` with deprecation warnings turned into errors — this surfaces
every deprecated call site:

```bash
python -W error::DeprecationWarning -m pytest
```

Or, in code under test:

```python
import warnings
warnings.simplefilter("error", DeprecationWarning)
```

This catches the deprecations; the hard behavior changes do **not** warn — search for them manually.

## base

### unreleased

**`pyramids.base._utils` is removed.** It is split into one module per concept, and the old path raises
`ModuleNotFoundError`. It was a private module, but this guide used to point at it for `apply_unpack`, so update
any import you have. No name or signature changed.

| Import | New module |
|--------|------------|
| `apply_unpack`, `carry_packing`, `carry_band_packing`, `write_packing` | `pyramids.base._packing` |
| `numpy_to_gdal_dtype`, `gdal_to_numpy_dtype`, `gdal_dtype_name`, `DTYPE_CONVERSION_DF` and the other type tables | `pyramids.base._dtypes` |
| `resolve_resampling`, `INTERPOLATION_METHODS`, `DEFAULT_RESAMPLING`, `resolve_cog_predictor` | `pyramids.base._resampling` |
| `Catalog`, `get_catalog` | `pyramids.base._catalog` |
| `require_optional`, `extra_hint` and the `import_*` helpers | `pyramids.base._optional_deps` |
| `color_name_to_gdal_constant`, `gdal_constant_to_color_name` | `pyramids.base._color_interp` |
| `reshape_as_image`, `reshape_as_raster` | import them from `pyramids` |
| `ogr_ds_to_gdal_dataset` | `pyramids.base._io` |

A lazy backend should import `apply_unpack` from `pyramids.lazy_support`, which is unchanged.

**`RasterLike` and `SpatialObject` no longer require the raster operations.** The structural types in
`pyramids.base.protocols` declared twelve members that moved to the engines — `crop`, `to_crs`, `overlay`,
`extract`, `read_array`, `to_file`, `change_no_data_value` and the overview family — so `Dataset` had
stopped satisfying its own published protocol. Those stubs are removed. What is required now:

- `SpatialObject`: the geo attributes plus `read_file` and `plot`.
- `RasterLike`: those plus the grid attributes and `from_array`.

If you wrote `isinstance(obj, RasterLike)` as a way of asking "can I crop this?", it no longer answers that
question — check the engine you need instead (`hasattr(obj, "spatial")`). Code that implemented the protocol
by hand can drop the operation stubs.

**`abfs://` now means Azure Data Lake Storage Gen2, not Blob.** It mapped to GDAL's `/vsiaz/` (Blob) and now maps
to `/vsiadls/` (Gen2), matching what `abfs` means everywhere else in the Azure and Hadoop ecosystems — it is the
Azure Blob *File System* driver, which is Gen2.

- If you used `abfs://` against a **Gen2** account, this is the fix: you were being routed to the Blob handler and
  now get the right one, with directory semantics.
- If you used `abfs://` against a **flat Blob** account, switch to `az://`, which is unchanged and still names
  Blob. Credentials are the same `AZURE_STORAGE_*` family either way.
- `abfss://` is accepted too, if you prefer to be explicit about TLS. There is no `adls://` scheme: the
  registered Azure Data Lake name is `adl://` (Gen1), which GDAL does not handle.
- The canonical `abfss://<filesystem>@<account>.dfs.core.windows.net/<path>` form is understood: the filesystem
  becomes the container and the account is dropped from the path, because GDAL takes it from configuration. The
  rewrite is deterministic — the same URL always yields the same `/vsi*` path — and if the URL names an account
  that disagrees with the configured one, a `UserWarning` says which account will actually be read. Set
  `AZURE_STORAGE_ACCOUNT` (or `AccountName=` inside `AZURE_STORAGE_CONNECTION_STRING`) to match, or use the bare
  `abfs://<filesystem>/<path>` form.

**`/vsiadls/` is now recognised as a remote, network-backed path.** Previously `is_remote()` and
`is_network_backed()` both returned `False` for a Gen2 path, so it was classified as a local file — opening still
worked, but anything reasoning about the path (credential handling, archive chaining) got the wrong answer.

**Archive chaining now covers every network handler, including for raw `/vsi*` paths.** A raster inside a zip
or tar is rewritten to `/vsizip/<handler>/...` for `/vsiadls/`, `/vsioss/` (Alibaba), `/vsiswift/` (OpenStack),
`/vsihdfs/` and `/vsiwebhdfs/`, not only for S3, Google Cloud, Azure Blob and `/vsicurl/`. Four of those have no
URL scheme at all, so the raw `/vsi*` spelling is the only way to name them — paths already in `/vsi*` form now
go through the chaining too, where before they were returned untouched. If you were chaining by hand, the manual
prefix is no longer needed, and a hand-built `/vsizip//vsioss/...` still works unchanged.

**Credentials are unchanged.** `/vsiadls/` reads the same `AZURE_STORAGE_ACCOUNT` / `AZURE_STORAGE_ACCESS_KEY` /
`AZURE_STORAGE_SAS_TOKEN` / `AZURE_STORAGE_CONNECTION_STRING` family as `/vsiaz/`, and honours
`AZURE_NO_SIGN_REQUEST` identically (verified: with it set both handlers skip the instance-metadata credential
lookup). `CloudConfig` gains an `azure_no_sign_request=True` flag so anonymous Azure reads have the same knob the
S3 side already had.

### 0.47.0

**`Dataset.epsg` no longer reports EPSG:4326 for a raster that has no CRS.** It previously substituted WGS 84
whenever the projection was empty, so an ungeoreferenced grid claimed a georeference it did not have — and that
claim propagated into `to_file`, `to_crs`, `bounds` and alignment checks. It now returns `None`, matching GDAL,
rasterio and geopandas, none of which substitute a default.

What changed, and what did not:

- **No CRS and no evidence** (a GeoTIFF or ASCII grid with an empty projection) → `epsg` is `None`. Operations
  that genuinely need a CRS raise `CRSError` naming the fix instead of proceeding.
- **A CRS with no EPSG authority** (geostationary, spherical-earth GRIB) → unchanged by this release. Note that
  `epsg` is *not* uniformly `None` here: `NetCDF` reports `None` for a geostationary grid (see #706), while a
  spherical-earth GRIB still resolves through `epsg_from_wkt`'s `4326` default. Read `crs` when you need the
  authoritative answer for such a grid.
- **A CF NetCDF with `degrees_east` / `degrees_north` axes and no `grid_mapping`** → still `4326`. CF leaves the
  datum implicit for these and the whole ecosystem reads them as WGS 84, so this is a reading of the file's
  metadata rather than an assumption. Three things narrow it:
    - Only a *coordinate* variable's units are evidence — one that declares `axis`, is named in a `coordinates`
      attribute (a curvilinear grid's 2-D lat/lon), or carries a conventional coordinate name. A data variable in
      `degrees_east` (a wind direction, a solar angle) is not evidence.
    - A **horizontal** axis carrying a linear unit (`m`, `km`) or plain `degrees`/`rad` vetoes it, so a projected,
      rotated-pole or geostationary grid is not relabelled on the strength of auxiliary lat/lon arrays. A
      **vertical** axis does not veto — its units say nothing about the horizontal frame. Vertical axes are
      recognised from CF's `axis: Z`, falling back to conventional names (`depth`, `lev`, …) only for a file that
      declares no axes at all.
    - The grid's own extent must fit in the lon/lat range. A metre-scale grid is not lat/lon whatever its
      metadata says.

**A CRS with no EPSG code now reports `epsg is None` too.** Previously any projection the EPSG register does
not name — an orthographic or geostationary projection, a rotated pole, a spherical-earth GRIB `GEOGCS` — fell
back to `4326`. That claimed WGS 84 for grids that are not WGS 84: an orthographic frame is not lat/lon at all,
and a spherical datum differs from the WGS 84 ellipsoid by up to ~20 km.

The CRS itself is unaffected — `ds.crs` still returns the WKT, `crs_spec()` falls back to it, and reprojection,
cropping and alignment all keep working. Only the *code* is absent, because there is not one. If your code reads
`ds.epsg` on such a grid, read `ds.crs` (or `crs_spec(ds.epsg, ds.crs)`) instead.

If you relied on the old default, set the CRS explicitly — `dataset.epsg = <code>` in process, or
`gdal_edit.py -a_srs EPSG:<code> <file>` on disk. To find affected code, look for `.epsg` used without a `None`
check, and for the `dataset.epsg or dataset.crs` idiom, which is now `crs_spec(dataset.epsg, dataset.crs)`.

### 0.46.1

**`import pyramids` no longer configures logging.** Previously, importing the package ran `Config()`, which
added a handler to the **root** logger, called `root.setLevel(logging.INFO)`, pinned six third-party loggers to
`WARNING`, and printed `Logging is configured.` to stderr. A library reconfiguring the root logger silently
takes over logging for the whole host application, so that is gone.

| Change | Kind | What you do |
|--------|------|-------------|
| Import no longer installs a console handler | behavior | Configure logging yourself, or ask pyramids for it |
| Root logger untouched (no handler, no `setLevel`) | behavior | Nothing — this is the fix |
| `Config` / `LoggerManager` default `level=INFO` → `None` | behavior | Pass a level to get console output |
| `Logging is configured.` announce moved from INFO to DEBUG | behavior | Nothing |
| Third-party loggers only quieted on request | behavior | Pass `quiet_third_party=True` to restore |

**If you saw pyramids log lines and want them back**, pick one:

```python
# Option A — you own logging (recommended for applications)
import logging

logging.basicConfig(level=logging.INFO)
import pyramids  # pyramids records propagate to your handler
```

```python
# Option B — let pyramids install its coloured console handler
from pyramids.base.config import Config

Config(level="INFO")
```

Option B sets `propagate = False` on the `pyramids` logger, so records are emitted once by pyramids' own
handler rather than twice (once more through your root handler). Do not combine it with Option A expecting
both to print.

Option B is reversible: a bare `Config()` removes the handlers pyramids installed and restores propagation.
That matters for test suites — pytest's `caplog` attaches to the *root* logger, so while `propagate` is
`False` a `caplog` assertion on a `pyramids.*` logger captures nothing and passes vacuously. If a dependency
opts in on your behalf, call `Config()` to hand the namespace back.

**If you relied on the third-party quieting**, pass it explicitly:

```python
Config(level="INFO", quiet_third_party=True)  # pins fiona/rasterio/shapely/matplotlib/urllib3/osgeo to WARNING
```

**Exception types on three dtype helpers changed** to a descriptive `ValueError`, from the incidental error
that leaked out of an empty table lookup. Only affects code catching the old type:

| Call | Before | After |
|------|--------|-------|
| `numpy_to_gdal_dtype(<unmapped dtype>)` | `IndexError` | `ValueError` |
| `gdal_to_numpy_dtype(gdal.GDT_Unknown)` | `AttributeError` | `ValueError` |
| `gdal_to_ogr_dtype(<complex band>)` | `TypeError` | `ValueError` |

## dataset

### unreleased

**The reductions of a `DatasetCollection` over time leave out the no-data number.** `mean`, `sum`, `min`, `max`, `std`,
`var`, `reduce`, `groupby` and `resample` skipped NaN only, and counted a declared number such as -9999 as a value. A
cell with 1 mm of rain on one day and a gap on the next had a sum of -9998. It is 1 now. The same holds for
`pyramids collection reduce` and `pyramids collection resample`. What changes in the results
([#2193](https://github.com/serapeum-org/pyramids-core/issues/2193)):

- The `Dataset` of `reduce` and `resample`, and the files of the two commands, have NaN in their gaps and declare NaN.
  They used to declare the number of the stack.
- A `sum` without any value is NaN. In a stack with NaN gaps it was 0.
- A stack of whole numbers that declares a number gives `float64`, because whole numbers have no NaN. One that declares
  none gives the same types as before.

Code that replaced the number with NaN first can drop that step. `DatasetCollection.data` still holds the number.

Some Zarr stores of `to_zarr` still have their gaps counted: those from packed files, and those from files that do not
all declare the same number. Such a store declares the number that the first file stores, and its gaps do not match it.
Reduce the files instead.

**`from_files` finds the date by `date_format`.** It looked for four, two and two digits in every name, so
`%Y%m%d%H%M%S` read `rain_20221105120000.tif` as 10 January 2022. Read such stacks again. Names like `rain_20221105.tif`
and `rain_2022-11.tif` no longer need a `date_regex`
([#2195](https://github.com/serapeum-org/pyramids-core/issues/2195)).

**A count or a delay below 1 is refused with a `ValueError`.** Three of these used to pass without an error, so check
code that computes the value ([#2098](https://github.com/serapeum-org/pyramids-core/issues/2098)):

- `ds.cog.preview(max_size=-1)`, and `pyramids raster advanced preview --max-size -1`, read the raster at its full
  size. Pass a `max_size` of at least the longer edge of the raster for that.
- `animate(interval=0)`, on a raster, a cube, a collection or a mesh, gave an animation. Saving it failed, unless
  `anim.save` was given an `fps`. Pass `interval=1` for the shortest delay, or leave it out when you pass an `fps`.
- `to_stac_item` with `histogram_bins=-1` left out the histogram, with a warning that the band has no value range.

`get_histogram(bins=0)` and `preview(max_size=0)` already failed, with a `ZeroDivisionError`.

**`to_stac_item` publishes a different `bbox` for some rasters.** Items of rasters at the 180 degree meridian could
claim to cover almost the whole globe. The item of a global raster that starts at another meridian, such as a grid from
0 to 360 or one in EPSG:3832, had a box of zero width, and the box of a world map in Equal Earth (EPSG:8857) held a
third of the map. A mesh was affected too. Their `bbox` and `geometry` are now right, so publish such items again. Items
of rasters away from the meridian are unchanged ([#2071](https://github.com/serapeum-org/pyramids-core/issues/2071)).

**`merge_rasters` no longer writes false zeros around a reprojected raster.** When a file declares no no-data value, or
one its data type cannot store (`NaN` in an integer file), the corners that reprojecting leaves empty used to be merged
as `0`. They overwrote other tiles, won every `min`, and pulled `mean` down. They are gaps now, and a mosaic with such
corners declares a no-data value for them. Rebuild a mosaic that was made from such tiles in different CRSs
([#2054](https://github.com/serapeum-org/pyramids-core/issues/2054)).

**`merge_rasters` combines the values of packed tiles, not their stored counts.** Tiles with a scale or an offset used
to give a mosaic of raw counts with `min`, `max`, `sum` and `mean`, and nothing in the file said so. The mosaic now
holds the decoded values, and declares `NaN` unless you pass a `no_data_value`. Remove any step that decodes such a
mosaic, or it is decoded twice. A tile with another scale or data type than the first one is no longer cut off at the
edge of the first. `first` and `last` are unchanged
([#2091](https://github.com/serapeum-org/pyramids-core/issues/2091)).

**A reduction by `merge_rasters` needs the same number of bands in every tile.** A one-band tile beside tiles of two
bands used to be copied into both, or to fail with an error about array shapes. It now raises a `ValueError` that names
the tile. Leave it out, or merge it on its own
([#2092](https://github.com/serapeum-org/pyramids-core/issues/2092)).

**`merge_rasters` keeps the band names and metadata that all tiles agree on.** `min`, `max`, `sum`, `count` and `mean`
lost them everywhere, and `first` and `last` on Windows ARM64. Code that looks for `Band_1` in such a mosaic finds the
name of the tiles instead ([#2085](https://github.com/serapeum-org/pyramids-core/pull/2085)).

**One tolerance decides when an edge is on a grid line: a millionth of a cell.** `io.read_array(bbox=...)`,
`spatial.crop(bbox=...)` and `Dataset.from_features(snap_to_template=True)` used a billionth, and `merge_rasters` a
millionth, so one box could select different cells. On grids of 1 m and finer the smaller value was below rounding
error, and a box exactly on the grid could come back with an extra row or column. An edge less than a millionth of a
cell past a line now counts as on it ([#2010](https://github.com/serapeum-org/pyramids-core/issues/2010)).

**`merge_rasters` accepts rotated rasters.** Tiles cut from one rotated grid used to fail, and now merge on that grid
without resampling. A rotated raster beside north-up ones used to be left out of the mosaic, with only a GDAL warning,
and is now resampled onto their grid. Check a mosaic that was built from such a mix: it was missing data
([#2009](https://github.com/serapeum-org/pyramids-core/issues/2009)).

**`to_crs`, `align` and `crop` mark the cells that they leave without data.** A reprojected raster does not fill its
new box, `align` can reach beyond the raster, and a crop to a polygon leaves out the cells outside it. When the raster
declares no no-data value, those cells held `0`, which reads as a measurement: a raster of sevens had a mean of 5.013
after `to_crs(3035)`. They now hold a value that the data does not use, and the result declares it: `NaN` for floats,
and a value that no band holds, such as -9999, for whole numbers
([#2171](https://github.com/serapeum-org/pyramids-core/issues/2171)). What changes for such a raster:

- The result declares a no-data value where it declared none, and a NetCDF file written from it has a `_FillValue`.
- A crop to a polygon is cut to the cells that hold data, as for a raster that declares a no-data value.
- A band that uses every value that could serve, such as a byte image that holds all 256, gets a mask of these
  cells instead. They still hold `0`, and `io.read_array(masked=True)` leaves them out. A whole NetCDF store cannot
  keep a mask, and warns.
- An image with an alpha band does not change: that band marks these cells already.
- `Dataset.from_band_files(align=True)` declares a value for the cells that a smaller file does not reach.
- A raster of whole numbers is read once to find the value, so `to_crs` is no longer lazy for it. Declare a no-data
  value on the raster to avoid that.
- For the zeros of before, call `analysis.fillna(0)` on the result.

**A crop and a reprojection of `int64` or `uint64` data keep the no-data value.** `spatial.crop` with a polygon and
`spatial.to_crs` gave a result that declared none, so its empty cells counted as data, and such a crop was not cut to
the polygon. For `uint64` the cells outside the polygon held 9223372036854775808
([#2174](https://github.com/serapeum-org/pyramids-core/issues/2174)).

**A crop keeps every cell in its place.** `spatial.crop`, and the crop of a NetCDF store and of a `DatasetCollection`,
removed every row and column without data, also in the middle of the result. The cells behind such a gap then had the
coordinates of other cells, without an error. It happened with a mask of several parts, such as two fields, and over
gaps of the data itself, such as land in a file of the sea. Only the border without data is cut off now, so such a crop
has more rows or columns than before, and each cell is where its value belongs. Make these crops again
([#2173](https://github.com/serapeum-org/pyramids-core/issues/2173)).

**A mask without a CRS is read in the CRS of the raster.** `spatial.crop(mask)`, the crop of a NetCDF store and of a
`DatasetCollection`, and `vector.to_geodataframe(mask=...)` took the coordinates of such a mask for longitude and
latitude. On a raster in metres that stopped with `Cutline transformation failed`, or found no cell. A mask in
longitude and latitude without a CRS worked on such a raster by that guess, and finds no cell now: the error says that
the mask has no CRS. Give it one with `mask.set_crs(4326)`. `crop(bbox=...)` without `epsg` has always read the box in
the CRS of the raster ([#2177](https://github.com/serapeum-org/pyramids-core/issues/2177)).

**Shapes made from a raster without a CRS have none either.** `vector.to_polygons`, `vector.contour` and
`analysis.footprint` labelled them EPSG:4326, whatever the coordinates were, so a reprojection of them gave wrong or
infinite coordinates without an error. If the code after them needs a CRS, declare it first on the raster with
`spatial.set_crs` ([#2175](https://github.com/serapeum-org/pyramids-core/issues/2175)).

**`merge_rasters` leaves no source out.** A raster that stores its southernmost row first (south-up) used to be left out
of the mosaic, with only a GDAL warning, or to raise when it was alone. It is merged now, and the mosaic is north-up.
`method="first"` and `method="last"` also left out a source whose bands differ from those of the others in number, data
type, colours, scale or offset. That raises a `RuntimeError` now, which names the source and the reason. Give such
sources the same bands first, for example with `analysis.astype`, or use a method that combines the values, such as
`"mean"`, which needs the same number of bands only. Check a mosaic that was built from such a mix: it was missing data
([#2151](https://github.com/serapeum-org/pyramids-core/issues/2151)).

**`spatial.crop(mask, touch=False)` gives whole cells or an error.** It keeps the whole cells inside the bounding box of
the polygon. On a south-up raster it did not cut the rows, or changed the size of the cells
([#2157](https://github.com/serapeum-org/pyramids-core/issues/2157)). A polygon or a box that holds no whole cell came
back with cells of zero or negative size, and raises a `ValueError` now. Pass `touch=True` for the cells whose centre
the polygon holds, or that the box overlaps
([#2158](https://github.com/serapeum-org/pyramids-core/issues/2158)).

**A crop of data without a CRS has none either.** `spatial.crop`, and the crop of a NetCDF store and of a
`DatasetCollection`, labelled such data EPSG:4326, whatever its coordinates were. If the code after the crop needs a
CRS, declare it first with `spatial.set_crs`, on a raster, a whole store or one of its variables. On the `base` of a
collection whose `values` were assigned, it does not reach the data that is cropped
([#2156](https://github.com/serapeum-org/pyramids-core/issues/2156)).

**`vector.to_geodataframe(mask=..., touch=False)` goes by the cell centres, as its docs say.** It also left out the
cells that stick out of the bounding box of the mask, so it can give more rows now.

**`vector.to_geodataframe(mask=...)` gives each cell its own place.** With the default `touch=True`, cells behind an
empty row or column, for example between two fields, had the coordinates of other cells, and the names of the bands were
lost. Check tables that were made with a mask of several parts, or over data with gaps. With either `touch`, a raster
that declares no no-data value gave rows of zeros for cells outside the mask. Those rows are gone.

**`io.read_array(threadsafe=...)` is renamed `thread_safe=`.** It matches the other parameter names. The old name
still works and reads the same pixels, with a `DeprecationWarning`, until 0.100.0. Passing both raises `TypeError`
([#2014](https://github.com/serapeum-org/pyramids-core/pull/2014)).

**`vector.to_geodataframe(mask=...)` takes every cell the mask overlaps, without a warning.** `touch=True`, the
default, used to do nothing: the cells were those whose centre the mask holds, as with `touch=False`. A small mask
that holds no centre raised, and now gives the cells it is in. Pass `touch=False` for the old rows. `spatial.crop` is
unchanged and goes by the cell centres ([#1974](https://github.com/serapeum-org/pyramids-core/issues/1974)).

**The flat method surface is gone; the engine accessors are the API.** Every member that forwarded to an
engine has been removed, along with the xarray-named aliases. `Dataset` went from 200 public members to 70
and `MeshDataset` from 182 to 65. The replacement is always the same shape — insert the engine:

| was | now |
|-----|-----|
| `ds.crop(...)`, `ds.align(...)`, `ds.to_crs(...)` | `ds.spatial.crop(...)` and friends |
| `ds.read_array(...)`, `ds.to_file(...)`, `ds.to_bytes()` | `ds.io.read_array(...)` and friends |
| `ds.where(...)`, `ds.fillna(...)`, `ds.clip(...)`, `ds.astype(...)` | `ds.analysis.<same name>(...)` |
| `ds.scale`, `ds.offset`, `ds.band_units`, `ds.color_table` | `ds.bands.<same name>` |
| `ds.gcps`, `ds.set_gcps`, `ds.rpcs`, `ds.orthorectify(...)` | `ds.georef.<same name>` |
| `ds.to_cog(...)`, `ds.is_cog`, `ds.read_part(...)`, `ds.preview()` | `ds.cog.<same name>` |
| `ds.slope()`, `ds.aspect()`, `ds.hillshade()` | `ds.terrain.<same name>()` |
| `ds.to_polygons(...)`, `ds.to_geodataframe(...)` | `ds.vector.<same name>(...)` |

A handful are renames rather than relocations, so search for these by name:

- `ds.bbox` → **`ds.total_bounds`**. Note the type: `bbox` returned a plain `list`, `total_bounds` returns a
  NumPy `ndarray`. Indexing and unpacking are unaffected, but `ds.total_bounds == [a, b, c, d]` compares
  elementwise and yields an array — wrap it in `list(...)` if you were comparing for equality.
- `ds.meta_data` → `ds.metadata`, `ds.set_meta_data(...)` → `ds.set_metadata(...)`,
  `ds.get_meta_data(...)` → `ds.get_metadata(...)`, `ds.band_meta_data` → `ds.bands.metadata`.
- `ds.nearest_cell(...)` and `ds.map_to_array_coordinates(...)` → `ds.cell.rowcol(points, clip=True)`.
  Pass `clip=True` explicitly: the old members clamped to the grid, `rowcol` does not by default.
- `ds.select_bands([...])` → `ds.bands.select([...])`.
- `ds.warped_view(crs)` → `ds.to_crs(crs, ..., multithread=True)`. On a `NetCDFBase` container, call
  `to_crs` on the container itself.
- `DatasetCollection.read_multiple_files(...)` → `DatasetCollection.from_files(...)`. This is not a kwarg
  rename: `with_order=True` with a `file_name_data_fmt` becomes `date_format=`, ordering without dates
  becomes `order_regex=`, and the two are mutually exclusive. `start`/`end` take `datetime` objects now,
  not strings.
- `DatasetCollection.to_cog_stack(...)` → `DatasetCollection.to_file(..., driver="cog")`.

`ds.plot(...)` and `ds.animate(...)` are NOT affected: they never carried a deprecation warning,
so the removal left them in place as supported entry points that delegate to `ds.glyph`. `plot` is
also required by `pyramids.base.protocols.SpatialObject`.

On `NetCDFBase` the xarray aliases are gone: `attrs` → `global_attributes`, `data_vars` → `variables`,
`dims` and `sizes` → `dimension_sizes`. `NetCDFBase` itself still declares its own 188-member surface — it
was never a facade layer — so only the aliases above change there. `NetCDFBase` keeps those members as shortcuts
to its engines (`nc.sel` for `nc.selection.sel`); on `MeshDataset` the engine accessor is the only spelling.

**An ODIM_H5 granule's `no_data_value` is now the sentinel it declares, not `None` (issue #1801).**
GDAL's generic HDF5 driver has no ODIM_H5 reader, so it never promoted `/datasetN/dataM/what`'s
`nodata` attribute to the band. `Dataset.read_file` now reads it out of the flattened
`datasetN_dataM_what_nodata` metadata key for any band GDAL left unset. Nothing else changes: every
raster whose band already declares a sentinel, and every non-ODIM file, is untouched.

- **Silent behaviour change on these granules.** On a DWD RADOLAN-RW composite `no_data_value` goes
  from `(None,)` to `(65535.0,)`, and `io.read_array(masked=True)` from 0 masked cells to 601729 of
  1320000 (45.6%). Code that treated the sentinel as data — summing a band, computing its own
  min/max — will change its answer, correctly: the valid range on that granule is 0–89, not 0–65535.
  There is no deprecation window, because the previous value was wrong rather than deprecated.
- **A multi-quantity granule resolves per subdataset.** Every subdataset's metadata carries all of
  the file's `*_what_nodata` keys, so the one belonging to the open band is selected by its group
  path (`HDF5:"f.hdf5"://dataset1/data1/data` -> `dataset1_data1_what_nodata`), and a group that
  declares no sentinel of its own reports `None` rather than borrowing another's. Opening such a
  granule whole is not a third case: it has no raster bands, so it warns `ContainerRasterWarning`
  and reports an empty `no_data_value` — reach the arrays through `subdatasets` /
  `open_subdataset(...)`.
- **`what/undetect` is not consulted.** ODIM separates "outside the measured area" (`nodata`) from
  "measured, no echo" (`undetect`); the latter is a real zero, so folding it in would discard data.

- **The band is stamped too, and that writes a sidecar.** The sentinel is set on the GDAL band as
  well as the `Dataset` attribute, so everything agrees: `analysis.stats()` now reports the real
  range (on a RADOLAN granule, 0–89 rather than min/max/mean all 65535) and `io.to_file()` exports
  a GeoTIFF whose band carries the sentinel, instead of one that looks like 45% real rainfall in
  QGIS. The price is a GDAL PAM sidecar — `<granule>.hdf5.aux.xml` appears beside an ODIM granule
  the first time pyramids reads it. It cannot be suppressed from the constructor (PAM is decided
  when the dataset is opened), and it is the same artifact `analysis.stats()` already writes for
  any raster.

**A band declaring CF's `missing_value` now reports it as `no_data_value`, not `None` (issue #1839).**
CF names a gap two ways, `_FillValue` and `missing_value`, and which one GDAL promotes depends on the
driver: the netCDF driver promotes both, while the generic HDF5 driver promotes `_FillValue` only and
leaves `missing_value` in the band's metadata. `Dataset.read_file` now reads it from there for any band
GDAL left unset. This is the band-level sibling of the ODIM change above — that sentinel lives in
*dataset* metadata under a convention-gated key, this one on the band under CF's own name.

- **Silent behaviour change on these files.** On a float32 HDF5 declaring `missing_value = -8888`,
  `no_data_value` goes from `(None,)` to `(-8888.0,)` and `io.read_array(masked=True)` from 0 masked
  cells to 17 of 20 on the test fixture. Code that treated the sentinel as data — summing a band,
  computing its own min/max — will change its answer, correctly. There is no deprecation window,
  because the previous value was wrong rather than deprecated.
- **`_FillValue` still wins, and a `.nc` is unaffected.** Only a band GDAL left unset is consulted, so
  a file carrying both attributes keeps the `_FillValue` GDAL already promoted (measured: both declared,
  `no_data_value` reports the `_FillValue`, not the `missing_value`), and every netCDF arrives already
  set and is skipped.
- **Not gated on `Conventions`.** Unlike the ODIM lookup, which requires `Conventions=ODIM_H5` because
  `what_nodata` is ODIM jargon, `missing_value` is CF's own attribute name with one meaning — including
  in the many products that declare no `Conventions` attribute at all, which a gate would exclude.
- **A vector `missing_value` is deliberately not reduced.** CF permits several sentinels; one
  `NoDataValue` cannot represent a set, so a band declaring `-8888 -9999` reports `None` rather than
  having one element picked for it. (Note `netcdf/utils.py` and `netcdf/netcdf.py` take the first
  element in their own CF readers — that inconsistency predates this change and is not resolved here.)
- **The band is stamped too, and that writes a sidecar.** As with ODIM, the sentinel is set on the GDAL
  band as well as the `Dataset` attribute so the two cannot disagree, and the price is the same GDAL PAM
  sidecar (`<file>.aux.xml`) appearing beside such a file the first time pyramids reads it.
- **The attribute survives an export, so the promotion repeats.** `io.to_file()` copies band metadata, so
  an exported GeoTIFF carries `missing_value` too — clearing its no-data (`DeleteNoDataValue`, or
  `pyramids raster edit-info --nodata none`) and reading it again re-promotes the same sentinel. This is
  not new to this change: an exported ODIM granule carries `dataset1_data1_what_nodata` and `Conventions`
  and behaves identically (measured: cleared, then re-read as `(65535.0,)`). To drop the sentinel for good,
  remove the metadata key as well as the no-data value.

**`cell.rowcol` is now the one world-to-array-index method (issue #1693).** "Which grid cell is this
coordinate in?" was offered five ways that disagreed. `rowcol` — the only one that inverts the exact affine —
absorbed the rest.

- **`rowcol` takes a point table.** Alongside scalars and sequences it now accepts a `FeatureCollection`, a
  `GeoDataFrame` (POINT geometry read directly) or a `DataFrame` with `x`/`y` columns, passed as the only
  positional argument, and returns an `(N, 2)` array of `[row, col]`. The container follows the input, so the
  scalar/sequence contracts are unchanged.
- **`rowcol` gained `clip=`.** `clip=True` clamps the indices onto the grid, so a point outside the raster
  reports its nearest edge cell; the default `clip=False` still reports the honest out-of-range index.
- **`nearest_cell` and `map_to_array_coordinates` are deprecated** (removal 0.90.0) — use
  `rowcol(points, clip=True)`, which takes the same tables and returns the same `(N, 2)` indices.
- **Breaking: a coordinate exactly on a cell boundary now resolves to the cell that contains it.** Under the
  half-open convention a boundary belongs to the upper/right cell. `nearest_cell`'s per-axis `argmin` resolved
  such ties downward, so it returned the neighbour: feeding `get_cell_coords(location="corner")` back through it
  gave columns `[0, 0, 1, 2]` for the first four corners of row 0 instead of `[0, 1, 2, 3]`. Indices for
  boundary-exact coordinates therefore shift by one. Coordinates strictly inside a cell, and coordinates outside
  the grid, are unaffected. This also applies to `extract(mask=<points>)`. The rule holds to the floating-point
  accuracy of the coordinates: on a rotated grid a cell corner is not exactly representable, so a coordinate the
  forward transform produced carries a rounding residue and flooring at an exact boundary can turn it into a
  one-cell difference. The inversion itself is exact to within a bit, so this is irreducible at the boundary.
- **Breaking: rotated grids are now indexed correctly.** The per-axis coordinate search could not represent a
  sheared lattice and mis-indexed it; inverting the affine resolves it. On a 4x4 rotated grid, round-tripping
  every cell centre went from 3 of 16 wrong to 0 of 16.
- The private inversions (`world_to_pixel`, `Window.from_bounds`) now route through `GeoTransform.invert`.
  `world_to_pixel` raises `ValueError` on a singular geotransform where it previously died with an opaque GDAL
  `TypeError`; `Window.from_bounds` keeps its existing `ValueError` wording.


**`apply` and `map_blocks` are co-located on the `analysis` engine and differentiated (issue #1690).** The two
"run a function over a raster" methods have incompatible `func` contracts — `apply` hands `func` a flat array of a
band's **domain** cells (no-data stripped), `map_blocks` hands it a whole 2-D **tile** (no-data included, same
shape back) — so they stay two methods, now side by side on `ds.analysis`.

- **`map_blocks` moved from the `io` engine to `analysis`.** `ds.analysis.map_blocks(...)` is canonical;
  `ds.io.map_blocks(...)` still works as a `DeprecationWarning`-emitting alias until it is removed in 0.90.0.
- **`Analysis.apply`'s default `band` flips from `0` to `None` (all bands).** This is a silent behavior change:
  `ds.apply(func)` on a multi-band raster now transforms **every** band and returns a result with the source's
  band count, where it used to transform band 0 and return a single band. Pass `band=0` explicitly to keep the
  old single-band behavior. `NetCDF.apply` on a multi-band variable view follows the same new default.
- **`apply`'s `elementwise=` keyword is deprecated (removal 0.90.0).** It was byte-identical to `map_blocks`'
  eager path for a per-pixel `func`; use `map_blocks` for a streaming/tiled map. `apply` stays the whole-array
  value-map.
- `DatasetCollection.apply` no longer emits a `DeprecationWarning` per timestep (it dispatched through the
  deprecated `Dataset.apply` facade; it now calls `dataset.analysis.apply` directly).

**`Dataset.read_file` now opens a single-raster `.zarr` store through the GeoZarr reader (issue #1457).** A
`.zarr` path previously fell through to GDAL's generic Zarr driver, which does **not** round-trip the GeoZarr
metadata `to_zarr` writes — `read_file("x.zarr")` returned a georeferenceless raster (`epsg` `None`, an identity
geotransform). It now routes to `Dataset.from_zarr`, so CRS, geotransform and band roles are recovered, identical
to calling `from_zarr` directly. This is a silent behavior change: code that read a `.zarr` through `read_file` and
relied on the (wrong) missing georeferencing will now see the real CRS and transform.

- A **cube** store written by `DatasetCollection.to_zarr` is a 4-D `(time, band, y, x)` stack, not a single
  raster. `read_file` now raises `ValueError` pointing at `DatasetCollection.from_zarr` instead of mis-reading it
  through GDAL. Open cubes with `DatasetCollection.from_zarr`.
- **Only pyramids-written GeoZarr stores are claimed.** A `.zarr` store is routed only when it carries the
  pyramids layout (a `data` array beside a `spatial_ref` node). Any other `.zarr` — a foreign / xarray-written
  store, a plain file that merely ends in `.zarr`, or a remote store needing credentials this call cannot forward
  — falls through to GDAL and is read exactly as before, so no previously-working read breaks.
- Because a routed GeoZarr store is read by `from_zarr`, the GDAL-only arguments (`read_only`, `file_i`,
  `open_options`, `gdal_env`) do not apply on that path; passing a non-default one emits a `UserWarning`.
- To bypass the routing and open a `.zarr` through GDAL directly (the old behavior), pass an explicit `driver=` or
  `vsi=` to `read_file`.
- Remote `.zarr` URLs (`s3://…/x.zarr`, `gs://…`, …) route the same way when they are reachable without extra
  credentials; for fsspec credentials call `from_zarr(store, storage_options=…)` directly, since `read_file` does
  not take `storage_options`.

**Naming cleanup (issue #1462): several members renamed to a single canonical spelling.** Each old name keeps
working as a `DeprecationWarning`-emitting alias (so existing code runs unchanged), except
`Cell.array_to_map_coordinates`, which is **removed** — it duplicated `Dataset.xy`, so call `xy` instead (note the
default: `array_to_map_coordinates` defaulted to cell corners, `xy` defaults to cell centres, so pass
`center=False` for the old behaviour). The renames:

| Old name | New name |
|---|---|
| `fill` | `analysis.fill_domain` (writes the data cells; `analysis.fillna` still writes the gaps) |
| `map_to_array_coordinates` | `cell.rowcol(points, clip=True)` — via `nearest_cell`, also removed at 0.90.0 |
| `array_to_map_coordinates` | **removed** — use `cell.xy` |
| `meta_data` | `metadata` |
| `meta_data_domains` | `metadata_domains` |
| `get_meta_data` | `get_metadata` |
| `set_meta_data` | `set_metadata` |
| `band_meta_data` | `bands.metadata` — went via `band_metadata`, itself removed at 0.90.0 |
| `bbox` | `total_bounds` — a NumPy array where `bbox` returned a `list`; `bbox` went at 0.90.0 |

`total_bounds` is now an abstract property on `RasterBase`; any third-party subclass that implemented only `bbox`
must also provide `total_bounds`.

**`Dataset.to_raster` → `to_file`.** `to_raster` was a redundant second name for `to_file`; it keeps working as a
`DeprecationWarning`-emitting alias and will be removed next major. Call `to_file` instead — the arguments are
identical.

**`DatasetCollection.first()` / `.last()` now return a `Dataset`, not a 2-D array.** Hard change, no deprecation
alias — the methods keep their names but their return type changed to match `iloc`. Add `.read_array(band=0)` to
recover the old array:

```python
cube.first()                      # before -> np.ndarray (2-D);  after -> Dataset
cube.first().read_array(band=0)   # the 2-D array, as before
```

**`Dataset.overlay` → `Dataset.zonal_stats`, and `zonal_stats` now returns a `GeoDataFrame`.** `zonal_stats`
accepts **either** a polygon `FeatureCollection` **or** an aligned categorical raster `Dataset` as its zones (each
distinct pixel value is a zone), and returns a `geopandas.GeoDataFrame` — one row per zone, carrying the zone
`geometry` plus one column per stat. The old `overlay` (`dict[class, list]`) is a `DeprecationWarning`-emitting
alias **scheduled for removal in 0.90.0**; use `zonal_stats(class_raster, raw_values=True)` and read its
`raw_values` column instead:

```python
# before
ds.overlay(class_raster)                       # -> {1: [10.0, 20.0], 2: [30.0, 40.0]}

# after
ds.zonal_stats(class_raster, stats=("mean",))                  # -> GeoDataFrame of per-class stats
ds.zonal_stats(class_raster, raw_values=True)["raw_values"]    # the raw grouped values (ndarray per class)
```

Notes:

- The polygon path now returns a `GeoDataFrame` instead of a plain `DataFrame` (a mostly transparent change —
  `GeoDataFrame` subclasses `DataFrame`); and `raw_values` is an object column that does **not** export to file
  formats (it is in-memory only and off by default).
- The deprecated `overlay` alias is *equivalent to*, not byte-identical with, the old `overlay`: it now
  **excludes the class raster's no-data cells** (the old `overlay` would have produced a dict key for the
  class-raster no-data value), and its values are `float64` rather than the base band's native dtype. Both are
  intentional improvements; code that `float(...)`-casts the values is unaffected.
- The old `overlay` streamed row strips (#967) so it never read the whole raster; the deprecated alias (and
  `zonal_stats` generally) reads the whole base band and class array, a memory regression that only affects code
  still on `overlay`.
- Raster-category zones now require the class raster to genuinely **share the base grid** (same size,
  geotransform and CRS), where the old `overlay` only checked row/column counts. A same-shape but misaligned
  class raster that `overlay` silently (and geometrically wrongly) accepted now raises `AlignmentError` — align
  it first, e.g. `classes = classes.align(base)`.
- The CLI follows: `pyramids zonal-stats` gains `--classes <raster>` for raster-category zones, and the `overlay`
  verb is deprecated (warns, points at `zonal-stats --classes`).

**CF-packed data is now unpacked on read, and the keyword is `unpack`.** Hard change, silent for the values —
nothing raises. A raster that declares `scale_factor` / `add_offset` (GDAL's `GetScale` / `GetOffset`) now reads
back in physical units as `float64` instead of raw stored counts.

```python
v = NetCDF.read_file(path).get_variable("VHM0")
v.read_array().max()
# before -> 1435.0   raw counts
# after  ->   14.35  metres, the honest answer
```

`stats()` and `plot()` follow the same rule; before, neither could produce a physical value at all. `stats()`
does it without re-reading — CF packing is affine, so `min`, `max` and `mean` take `raw * scale + offset` while
`std` takes `|scale|`.

**A raster that is not packed is untouched.** The identity is short-circuited: same values, same dtype, no
copy, no `float64` promotion. It counts in every spelling it arrives in — GDAL answers `None` for a band that was
never packed, while `Dataset.scale` / `.offset` report that as `1.0` / `0.0`, and a file may store the identity
outright. If your rasters are unpacked — nearly all GeoTIFFs — nothing changes.

**`scaled=` is gone; use `unpack=`.** The two names were the same concept in two places
(`IO.read_array(scaled=)` for rasters, `NetCDF.read_array(unpack=)` for CF variables), both defaulting off and
both routing to the same primitive. There is one keyword now, defined on `Dataset` so `NetCDF` inherits it, and
no alias:

```python
ds.read_array(scaled=True)   # before
ds.read_array()              # after — unpacked by default
ds.read_array(unpack=False)  # after — the raw store, when you want it
```

**`apply()` no longer truncates, and no longer corrupts a packed raster.** Two separate faults. It built the
output at the *source* band's type, so a float-valued function on an integer raster was written back as
integers — `1435 * 0.01` stored `14`, not `14.35`. It also dropped the band's `scale` / `offset` while keeping
the raw values, so `apply(lambda a: a)` — the identity — changed a packed variable's physical value from 2.5 to
100.0. The output now takes the function's own result type, and reads reaching `apply` are already physical, so
the packing is genuinely spent rather than silently discarded. This holds for **both** arms: the out-of-core
`elementwise=True` path sizes its per-tile buffer from the same probe as the destination band, where it used to
round the result back into the source's type before the wider band ever saw it. A scalar-only callable
(`math.sqrt`) is probed the way it is run, through `np.vectorize`, so it is not truncated either.

A function whose result GDAL has no type for (an `object` array) still writes at the source type, as before.

**An operation that copies the store keeps the packing; one that computes new values spends it.** This is the
rule that makes the default safe, and it is worth knowing if you subclass or read the internals. A crop, a
seam join across the antimeridian, the container-wide fan-out — these move stored bytes, so they read with
`unpack=False` and carry `scale_factor` / `add_offset` onto the result: a cropped `int16` CMEMS variable stays
`int16` and still declares its recipe, rather than quadrupling in size as `float64`. `apply`, `from_array` and
the reductions produce values the packing has already been spent on, so their results declare none.

Two consequences you may see:

- a packed raster survives `crop`, `to_crs` (both the plain and `maintain_alignment=True` forms), `resample`
  and `align` with its `scale` and `offset` intact. Several of these dropped the packing before: the cutline
  border-trim silently discarded it (a `Dataset` lost it outright; a `NetCDF` variable kept it only in a Python
  attribute), and the three `ReprojectImage` paths never carried it at all;
- for a NetCDF variable, `_scale` / `_offset` are authoritative for the read when set, and the band's own
  `GetScale` / `GetOffset` are the fallback. Everything that *applies* the packing resolves it through that one
  rule — both read arms, `stats`, `get_histogram`, `point` / `read_part` / `preview` / `read_overview_array` /
  `get_tile`, `set_variable` and the streaming transforms — so none of them can answer in different units for
  the same band. On a `NetCDF` variable the public `scale` / `offset` properties answer from the same rule, so
  a `sel()` result -- whose band declares nothing and whose recipe lives only in Python -- reports the factor its
  values are actually unpacked with, and assigning to either updates that recipe rather than being outranked
  by it.

**`no_data_value` stays a *stored* value, and that is the second half of the contract.** CF puts `_FillValue`
in the packed datatype, GDAL reports it that way, and it is what gets written back — so it is left alone.
The consequence is that you cannot compare it against a default read:

```python
values = ds.read_array()          # physical: the gap reads as -98.49
ds.no_data_value                  # stored:   (-9999.0,)
values == ds.no_data_value[0]     # never true on a packed raster
```

Inside the library every such comparison is now made in one consistent unit. Where a mask is wanted, it is built
against the stored counts and the values unpacked afterwards; where the sentinel is handed on as a *value* — to
cleopatra, to a feature table, to an ASCII grid's `NODATA_value` header — it is expressed in the physical units
the array holds. The two pick out the same cells, because the packing is affine and a zero or non-finite
`scale_factor` is refused. If you were doing that comparison yourself, use `read_array(masked=True)`, which masks
in stored units and hands back physical values, or read with `unpack=False` and mask before you scale.

**A transform always works in physical units; the destination only decides how the result is stored.** `apply`,
`map_blocks` and `stream_transform` hand your function physical values, and a gap in the source comes back as the
result's declared sentinel whatever the function does to it. `stream_transform(out=...)` into a destination that
declares a recipe — including the in-place `out=ds` form — packs the result with *that destination's* recipe,
`(value - offset) / scale`, rounded to its dtype, so source and destination need not share a packing. An
in-place `lambda t: t * 2` therefore doubles the physical values, not the stored counts.

**`merge_rasters` inherits its no-data from the sources instead of defaulting to `0`.** A hard behavior change,
and the reason is that `0` is real data in most rasters worth merging: sea-level land in an elevation or
bathymetry model, the zero crossing of an anomaly or difference raster. The old default stamped `0` on the
mosaic, so every such cell disappeared from masked reads, from `stats()` and from any plot — a Copernicus DEM
mosaic of the Nile Delta lost 45.9% of the scene to it. It also discarded whatever the sources declared, in
both directions: their marker was not inherited, and a cell that *was* no-data arrived in the mosaic as a real
value.

`no_data_value` now defaults to inheriting:

- **Sources agree** — the mosaic declares that value. Nothing else changes.
- **Sources disagree** — the first one wins and a `UserWarning` names both, instead of silently picking.
- **No source declares one, and the sources leave a gap** — a marker is chosen, because those uncovered pixels
  are still written and leaving them undeclared makes them read as measurements. The choice is the value such a
  pixel already holds where the output's data type can store it — `NaN` for a floating mosaic, and always for
  `method="min"`, `"max"` and `"sum"`, which write `Float64`. An integer band has no `NaN`, so there the marker
  is instead a value that band *can* store and that the mosaic's own cells do not use (`65535` for a `UInt16`
  scene holding small numbers, `-9999` for a signed one), and the compositing step is filled with it so the gaps
  really hold what the output declares. Only a mosaic whose data uses every value its type could spare is
  written without a marker, and that warns.
- **No source declares one, the sources tile their area, and the band has no `NaN`** — nothing is declared,
  because there is nothing to mark. Choosing a value would mean reading every source to prove it unused, which
  is the expensive half of the paragraph above and buys nothing when no pixel is uncovered. Whether they tile is
  answered from the footprints, without reading a pixel. This case is the integer z-order mosaic only: a
  floating one still declares `NaN`, and so do `method="min"`, `"max"` and `"sum"` whatever the footprints,
  because `NaN` costs nothing to prove unused.

Previously all of this was `0`: on an integer band `0` was also the only thing hiding the `NaN` that `init` puts
in the VRT, which the band cannot store.

Related behaviour that changed with it:

- **The reduction methods' uncovered pixels changed value**, not just their declaration — they used to be `0.0`
  and are now the inherited marker (e.g. `-9999.0`) or `NaN`.
- **`method="min"`, `"max"` and `"sum"` over integer sources were wrong before and are now right.** Each source
  was warped into its own data type before being folded, where the `NaN` marking its uncovered area was rounded
  to `0`; those zeros then won every `fmin` and were added by every `sum`, so a mosaic of integer tiles that did
  not tile contiguously was corrupted whatever `no_data_value` said: `min` collapsed to that value everywhere,
  `sum` had it added into every cell, and `max` kept its covered data but lost the gaps. Sources are now warped
  into the `Float64` the reduction writes.
- **The marker now reaches the pixels it marks.** Uncovered pixels used to hold `init` (`NaN` by default) while
  the mosaic declared something else, so a mosaic inheriting `-9999` declared `-9999` over gaps holding `NaN`
  and `read_array(masked=True)` masked none of them. The gaps are now filled with whatever is declared.
- **An inherited value the output band cannot store is replaced, with a warning.** Integer sources can declare
  `NaN` — `Dataset.no_data_value` reports it for an integer raster asked for one — and GDAL then refused the
  marker outright ("Nodata value was not set to output band"), leaving the mosaic unmarked.
- **Each source's own no-data now marks that source's holes.** `n` is an override, and its default `"nan"` was
  passed to `gdal.BuildVRT` as one, replacing every source's declaration. Tiles that declared different values
  therefore had all but the winner's holes composited as real measurements — a tile declaring `-32768` beside
  one declaring `-9999` read its holes back as `-32768`. The default now means "no override". If you were
  relying on `n`'s default to ignore `NaN` cells in sources that declare nothing, pass `n=` explicitly.
- **A numeric `init` is a preference, not an instruction.** While the marker is being inherited, `init` is
  offered to the sentinel search as the preferred candidate and taken only if the mosaic's own cells do not hold
  it. `init=0` over tiles containing real zeros would otherwise have become the declared marker and masked them
  — #1086 again, through a different argument. Being passed over warns.
- **`no_data_value` is validated.** A value that names no number used to reach `gdal.Translate`, which answered
  "Nodata value was not set to output band" and wrote no marker at all; it now raises `ValueError`. The string
  `"inherit"` is accepted as the default, since that is how the default renders in `help()` and in the API docs.

Migrating:

- **If you relied on the `0` default, pass it explicitly**: `merge_rasters(src, dst, no_data_value=0)` restores
  the old declaration, and is worth a second look — it masks every genuine `0` in your inputs. It does not
  restore the old *pixels*: the three changes in the third bullet below apply whatever you pass, so the gaps now
  hold `0` rather than `init`. Add `init=` alongside it to keep the old fill.
- **If you want no marker at all, pass `no_data_value=None`.** Both write paths honour that, and neither stamps
  anything.
- **If you were passing `no_data_value=` already, the marker is unaffected — but the pixels can still change.**
  Three of the bullets above apply whatever you passed: each source's own holes are now skipped rather than
  composited, the integer reductions were corrected, and — new — the pixels no source covers are now filled with
  your marker instead of with `init`, so that the marker you asked for actually masks them. Pass `init=`
  alongside it to keep the old fill. On a z-order merge these three are the only changes; a `min`/`max`/`sum`
  merge of integer sources changes more, because it was wrong.
- The value is read from the sources' band 1, in the order you pass them, so ordering decides a disagreement.
- `DatasetCollection.merge` forwards the same default, so it answers identically.

**`count_domain_cells` refuses an out-of-range band with `ValueError`, not `IndexError`.** Asking for a band the
raster does not have used to reach `self._ds.no_data_value[band]` and surface `IndexError: tuple index out of
range`, which names neither the band nor the dataset. It now raises the same message the rest of the package
gives for a bad band, as `convert_units` and `get_overview_dataset` already did:

```python
>>> dataset.count_domain_cells(band=5)
ValueError: band 5 is out of range for a 1-band dataset.
```

- **Change `except IndexError` to `except ValueError`** if you wrapped the call. Nothing else about the count
  changes, and a valid band behaves exactly as before.
- **Only the too-large case changes.** A negative band already raised `ValueError` with this same message, from
  the read layer further down, so `count_domain_cells(band=-1)` is unaffected. It is simply refused earlier now,
  before any data is read.
- The new `domain_area` refuses the same bands the same way, so the pair stays consistent.

**The web-service readers accept a bbox that crosses the antimeridian.** Additive if you pass an ordinary box; a
hard change if you relied on `minx > maxx` being rejected. `Dataset.from_wcs`, `from_wms`, `from_wmts` and
`from_ogc_coverages` used to raise `ValueError: bbox must have minx < maxx and miny < maxy` for
`(170, -10, -170, 10)` — while `Dataset.crop` had served exactly that box for a long time, by splitting at the
180 degree seam. The readers now split too: two requests, one per side, concatenated into one raster whose
geotransform continues past the seam (`170 .. 180` then `180 .. 190`) instead of jumping back to `-180`.

- **A transposed longitude pair is no longer caught, and that is the price.** A network reader has no grid to
  measure the bbox against — it is fetching the grid — so `(6, 51, 5, 52)`, a west/east pair entered the wrong
  way round, now reads as a 359 degree wrap and issues two large requests rather than raising. If you were
  relying on that `ValueError` to catch swapped arguments, check the bbox yourself before the call. **Latitude
  is unaffected**: `miny >= maxy` is still an error, because there is no seam in latitude.
- **Two wrapping bboxes are refused rather than approximated**, both on the `from_wms` / `from_wmts` side: one
  with a projected `crs`, where there is no 180 degree meridian and `minx > maxx` really is inverted; and one
  with a corner outside `-180 .. 180`, where "west of the seam" stops meaning anything.
- **`from_wms`'s `size` is the width of the whole result**, divided between the two halves at one shared
  resolution, with the seam snapped to the nearest pixel boundary. The two widths sum to the `size` you asked
  for, odd or even, so a wrapping request returns the image dimensions a non-wrapping one would. A wrapping
  request needs at least 2 pixels of width, since one pixel cannot straddle the seam.
- **`from_wms(resolution=...)` is now capped at 25,000 px per axis.** Hard change, and it applies to ordinary
  non-wrapping reads too: `from_wms(bbox=(5, 51, 6, 52), resolution=0.00001)` used to return a 100,000 x 100,000
  image and now raises `ValueError`. The cap exists because accepting a wrap made a transposed bbox silently
  span 359 degrees — at a fine resolution that becomes two `GetMap` requests of a few hundred thousand columns
  each, which no server will serve. `size=(width, height)` is **not** capped: a size you state outright cannot be
  amplified by a mistake in `bbox`, so it is still taken verbatim. If you were relying on a very fine
  `resolution`, pass `size=` instead.
- **`from_wmts` measures the seam offset in the layer's native CRS** rather than assuming 360 — about
  40,075,017 m for a Web Mercator layer — and only computes it when there is a seam, so a non-wrapping read is
  byte-identical to before.
- **`from_ogc_coverages` sizes the two halves together** when no `resolution` is given: the combined span is
  capped once and the resulting pixel size applied to both. Sizing each half against the cap on its own would
  give them different pixel sizes and row counts, which cannot be concatenated at all.
- **A wrapping `from_wcs(direct=True)` read should pass `resolution=`.** Direct mode has no descriptor to read, so
  the two halves are independent `GetCoverage` requests; with a `resolution` they are snapped onto one lattice,
  and without one nothing constrains the server to grid them alike. A mismatch is refused with
  `antimeridian halves were produced at different resolutions` rather than stitched into a misaligned raster.
- **A seam read through `from_wcs` or `from_ogc_coverages` returns a plain `Dataset`**, even when called on a
  subclass, because those two merge by rebuilding through `Dataset.from_array`. `from_wms` and `from_wmts` stitch
  into a GDAL handle and wrap it with the class they were called on, so a subclass survives there. Only relevant
  if you call these classmethods on a `Dataset` subclass; nothing in `pyramids` does.

**Two rasters can now be combined directly, and `Dataset` gained arithmetic operators.** Additive — nothing that
worked before behaves differently. `ds.combine(other, func)` runs a binary function over two aligned rasters and
returns a `Dataset` on the left operand's grid, and `-`, `+`, `*`, `/` between two rasters are thin wrappers over
it. Previously this meant reading both bands into numpy, computing, rebuilding a `GeoReference` from one of the
inputs and wrapping the result with `from_array` — the step where georeferencing gets lost.

- The operands must already share a grid; a mismatch raises `AlignmentError` rather than resampling. The new
  `ds.same_grid(other)` predicate answers the question in advance, and `align()` is the explicit fix.
- A **scalar** operand is accepted on either side: `ds * 2`, `2 * ds`, `20 - ds` and `ds >= 5` all work. A scalar
  takes the same route as a raster operand, so `ds * 2` and `ds * other` agree on band count, dtype and sentinel.
  That is deliberately not the same as `ds.apply(lambda v: v * 2)`, which maps the domain values and keeps the
  source's sentinel — reach for `apply` when you want that contract. `bool` and complex scalars are still
  refused.
- A cell that is no-data in either operand is no-data in the result. An **integer** result's sentinel is derived
  against the values `func` computed, so no in-range number is claimed as a gap by the arithmetic that produced
  it, and one that masked nothing declares **no** sentinel at all. A **floating** result always declares `NaN`:
  a cell `func` computed as `NaN` (`0/0` in a normalised difference) has no value, so it is a gap and the result
  says so. Pass `no_data_value=` to choose one, or `no_data_value=None` for no masking.
- `sum(rasters)` works: `__radd__` absorbs the `0` that `sum()` seeds with, returning a copy so a one-element
  sum never aliases its input. Absorption is symmetric and is not limited to the integer seed — adding any real
  scalar equal to zero, or multiplying by any equal to one, short-circuits to a copy on **either** side, so
  `ds + 0`, `0.0 + ds` and `ds * 1` are copies too. `ds - 0` is absorbed as well, on the right only — `0 - ds`
  negates. `ds / 1` is not: true division widens an integer band to `float64`, so it is no no-op. Absorption
  is what keeps the two spellings of one commutative expression from disagreeing: routed through
  `combine`, `ds + 0.0` would widen an `int16` band to `float64`
  where `0.0 + ds` is byte-identical, and `ds + 0` would drop the band's declared sentinel. Every other scalar
  computes through `combine`, so `1 + ds` returns a raster rather than raising. The copy is a real cost:
  `sum()` and `math.prod()` each materialise one extra full raster that `functools.reduce(operator.add,
  rasters)` does not, which matters near the memory limit.
- `combine` is whole-array: both operands are read in full. For rasters near the memory limit use
  `map_blocks` or `read_array(chunks=)`.
- The module-private `_same_grid` helper in `pyramids.dataset.dataset` moved to `Spatial.same_grid`, faced on
  `Dataset`. It was never public, but anyone importing it directly must switch to `a.same_grid(b)`.
- `<`, `<=`, `>` and `>=` between two rasters, or between a raster and a real scalar, return a Byte mask
  (`1`/`0`, and `255` wherever either operand was no-data). `==` and `!=` are **not** overridden — they stay
  identity-based, so `Dataset` remains usable in `assert`, in sets and as a dict key; use
  `a.combine(b, np.equal)` for the mask.
- `math.prod(rasters)` folds like `sum(rasters)`; both absorb their identity scalar from either side, and
  compute for every other scalar.

**`bool(ds)` now raises — replace `if ds:` with `if ds is not None:`.** Hard change. A raster holds one value per
cell, and a comparison between two rasters is itself a raster, so there is no honest single truth value. Reduce
explicitly — `bool(np.asarray((a >= b).read_array()).all())` — and use `is not None` for presence checks. numpy,
pandas and xarray all refuse a truth value for the same reason.

The refusal is what keeps the new comparison operators safe. Before this release `a >= b` raised `TypeError`, so
`if a >= b:` and `sorted(rasters)` were errors; making them return a raster without also refusing a truth value
would have turned those errors into silently wrong answers, which is why the two ship together.

**`np.<ufunc>(ds, ...)` now raises `TypeError`.** Hard change. `Dataset` sets `__array_ufunc__ = None`, so numpy
defers instead of treating a raster as an opaque object. Previously `np.array([0.0]) + ds` returned an object
array holding a raster copy — a silent wrong answer rather than an error. Use the operators, or `combine`.

**`Dataset.dtype` reports numpy's spelling, so a Byte raster reads `uint8` rather than `byte`.** Hard change,
silent — the property still returns one string per band, but two of the catalog's names moved, two half-precision
types became reachable, and one band type that used to return a value now raises. The names are numpy's wherever
numpy has one, which is what STAC's `raster:bands[].data_type` wants; GDAL's complex-integer and complex-half
types have no numpy name, so those keep the catalog's own spelling rather than all collapsing onto `complex64`.

| Band type | Before | After |
|---|---|---|
| `GDT_Byte` | `['byte']` | `['uint8']` |
| `GDT_CFloat64` | `['complex-float64']` | `['complex128']` |
| `GDT_Float16` | `IndexError` from the catalog lookup | `['float16']` |
| `GDT_CFloat16` | `IndexError` from the catalog lookup | `['complex-float16']` |
| `GDT_Unknown` | the catalog's empty name — a float `NaN`, not a `str` | `ValueError` naming the code |
| everything else (`uint16`, `int32`, `float32`, `complex-int16`, `complex-float32`, …) | unchanged | unchanged |

`byte` and `complex-float64` are the two that break working code: a `ds.dtype[0] == "byte"` branch stops
matching, and anything that feeds `dtype` into STAC, a manifest or a filename emits a different string. Search
for string comparisons against `"byte"` and `"complex-float64"` and update them.

Feeding the value *back* is better off than it was. `numpy_to_gdal_dtype("byte")` returned `14` — `GDT_Int8`,
a different band type — so `numpy_to_gdal_dtype(ds.dtype[0])` on a Byte raster silently produced the wrong
code; `"uint8"` gives `1`, which is right. `"complex-float64"` raised `TypeError` there and `"complex128"`
gives `11`. The two half-precision rows are an addition, not a break — they raised before. `GDT_Unknown` turns
a value into an exception, but the value it returned was a `NaN` that violated the property's own `list[str]`
contract, so nothing could have used it.

**`Dataset.copy()` with no `path` returns a dataset in `"write"` mode, even when the source was read-only.**
Hard change, silent — the copy used to inherit the source's access mode:

```python
ds = Dataset.read_file("raster.tif")     # read_only
clone = ds.copy()

# Before
clone.access          # 'read_only'   <- a write raised ReadOnlyError
# After
clone.access          # 'write'
```

An in-memory copy is a fresh `MEM` raster that nothing else references, so refusing writes on it protected
nothing — the source file is untouched either way — while a `copy()` taken specifically to get a mutable
working copy of a read-only file could not be written to, and the `ReadOnlyError` advised reopening the
*source* with `read_only=False`, which is not what the caller wanted. Copying **to a path** is unchanged in
spirit: a format that supports `Create` gives `"write"`, and a write-by-copy-only format (`.png`, `.jpg` /
`.jpeg`, `.jp2` / `.j2k`, `.asc`) still gives `"read_only"`, because `CreateCopy` hands back a read-only
dataset for those. If you relied on the copy being read-only as a guard, guard it yourself — there is no
parameter to ask for the old mode.

**A no-data value the band cannot store is no longer replaced with the dtype's maximum.** Hard change, silent
on the read path and loud on the write path. A `NaN` sentinel cannot be stored in an integer band, and the
unsigned types wider than a byte used to answer that by substituting their own maximum: a `uint16` band asked
for `NaN` came back declaring `65535`. Every genuinely-65535 cell in it — the saturated end of a scaled
reflectance product, the void value of a DEM — was then out of domain, and `align` handed the raster to
`gdal.ReprojectImage`, which rewrote those real 65535s to 65534 to keep them distinguishable from the sentinel.
`uint8` was excluded from the substitution for exactly this reason (255 is white in 8-bit imagery); the wider
types now follow the same rule, so there is one rule across all of them.

| dtype and no-data | Before | After |
|---|---|---|
| `uint16` + `NaN` | `(65535,)` | `(nan,)` |
| `uint32` + `NaN` | `(4294967295,)` | `(nan,)` |
| `uint64` + `NaN` | `(18446744073709551615,)` | `(nan,)` |
| `uint8`, signed, floating + `NaN` | `(nan,)` | `(nan,)` — unchanged |
| any dtype, `no_data_value=None` | `(None,)` | `(None,)` — unchanged |

Two knock-on effects to look for:

- **`change_no_data_value(None)` on a `uint16` / `uint32` / `uint64` raster now raises `NoDataValueError`**,
  where it used to succeed and leave the dtype maximum behind. `uint8` and the signed types already raised.
  Pass a sentinel the band can hold, or leave the band without one.
- **A raster that declares no storable sentinel now really has no no-data**, so `count_domain_cells`, `apply`,
  `fill` and the statistics treat every cell as data. That is the honest answer for a band with no free value,
  and it is what a `uint8` raster already did.
- **`Dataset.create(..., no_data_value=np.nan)` returns a different canvas**, not just a different declaration.
  Creating a band fills it with the sentinel it just declared, so the substitution used to leave every cell
  out of domain; with nothing storable to declare there is nothing meaningful to fill with, and the band keeps
  the driver's zeros:

  | `create(rows=3, columns=4, dtype=…, no_data_value=np.nan)` | Before | After |
  |---|---|---|
  | `uint16` | declares `65535`, holds `65535`, 0 domain cells | declares `NaN`, holds `0`, 12 domain cells |
  | `uint32` | declares `4294967295`, holds that, 0 domain cells | declares `NaN`, holds `0`, 12 domain cells |

  If you used that call as an out-of-domain canvas and wrote only the cells you cared about, the untouched ones
  are now real zeros that every consumer counts as data. Create the raster with a sentinel the dtype can hold
  instead, and the old behaviour returns unchanged.

What has **not** changed is the repair applied when a caller asks for a sentinel that overflows the band:
`Dataset.from_array(uint8_array)` still warns that the default `-9999` is out of range and stores `255`. There
the caller asked for a sentinel and it did not fit, so picking a storable one honours the request; the removed
substitution fired when the caller asked for *no* sentinel, and answered a question nobody posed.

**`crop` derives the value it writes into masked cells, and declares it on the result.** Hard change, and the
fix for two bugs. Cropping has to put *something* in the cells the mask excludes, and it used to write the
source's declared sentinel — which is why a multi-band `uint8` or `int16` crop raised
`ValueError: cannot convert float NaN to integer` outright, and why a `uint16` crop silently relied on the
substitution above.

The cropped output now carries a fill chosen **against the band's own data**: the band's sentinel when it can
store one, otherwise the first value that fits the dtype and occurs nowhere in the band (`NaN`, then `-9999`,
then the dtype's extremes, then a scan of the remaining range for the narrow integer types). That value is set
as the **output's** `no_data_value`, so the result says which cells are absent instead of leaving a bare `0` or
a fabricated maximum indistinguishable from a measurement. A band that holds every candidate raises
`NoDataValueError` naming the fix rather than reclassifying a real observation as a gap.

A band that declares **no** sentinel is derived for too, on this path. That is not inventing a property the data
lacked — the crop is what makes those cells absent — and what it replaces was collide-or-crash. Measured on the
previous release, a raster-mask crop of a band declaring nothing:

| dtype | single band | multi-band |
|---|---|---|
| `uint16` / `uint32` | `TypeError` | wrote **and declared** the dtype maximum |
| `uint8` / `int16` | `TypeError` | `TypeError` |
| floating | `NaN`, declared | `NaN`, declared |

Because the output now declares a sentinel the trim recognises, a raster-mask crop also removes rows and columns
that the mask excluded entirely — so the result can be smaller than the mask's extent. That is not new behaviour,
only newly reachable: a `float32` band, whose `NaN` was always storable, was trimmed the same way before. A 4x4
raster masked along its first row and column comes back 3x3 for every dtype now, where the integer cases used to
raise instead.

The one case that completed is the one this issue exists for: `_check_no_data_value` turned the band's `None`
into 65535, wrote it into the excluded cells and declared it, so every genuinely-65535 cell in the band became
out-of-domain on the output. Every other integer case raised
`TypeError: int() argument must be ... not 'NoneType'`, single- and multi-band alike. A floating band is
unchanged — it gets `NaN`, which is what that path already wrote and declared.

```python
# uint8 source asked for a NaN sentinel, data in 1..7
out = src.crop(mask)
out.no_data_value      # (255.0,) -- derived, and declared
# Before: ValueError: cannot convert float NaN to integer (multi-band)

# uint8 source declaring nothing at all
out = src.crop(mask)
out.no_data_value      # (255.0,) -- derived, and declared
# Before: TypeError: int() argument must be ... not 'NoneType'
```

A polygon (cutline) crop is the same story from the other side, with one deliberate difference: a band that
declares no sentinel is left alone there. That path does not write the excluded cells itself — GDAL fills them —
so stamping a `-dstnodata` would put a sentinel on the output that the source never had, which the netCDF
fan-out would then carry onto a rebuilt variable. Only a band with a sentinel it *cannot store* gets one.

For that band, the border outside the cutline was GDAL's default `0` — a real observation on most bands, and
declared nowhere. The trim that removes the fully-outside rows and columns works by reading the sentinel back,
so it recognised nothing there and left the border in place: an integer raster came back larger than the same
crop of a float one. It now gets the derived fill, is trimmed to the polygon, and declares what its border
holds.

| `crop(polygon)` of an 8x8 raster asked for a `NaN` sentinel | Before | After |
|---|---|---|
| `uint8` / `int16` | 6x6, border of undeclared `0` | 4x4, border declared |
| `uint16` / `uint32` | 4x4, border declared `65535` | 4x4, border declared — now derived |
| `int64` | 6x6, border of undeclared `0` | 4x4, border declared |
| `uint64` | 6x6, border of undeclared `0` | 6x6 — unchanged, see below |
| `float32` (a storable `NaN`) | 4x4 | 4x4 — unchanged |

`uint16` and `uint32` were already trimmed and already declared, because the substitution being removed had
given them `65535` / `4294967295` before the crop ever ran. What changes for them is only where the value comes
from: derived against the band's data rather than fabricated, so it can no longer be a value the band holds.

`uint64` is left alone deliberately. `-dstnodata` reaches GDAL as text it parses into a C double, and that
dtype's maximum does not survive the trip — it arrives rounded to `2**63`, which GDAL announces and then writes
into the pixels. Declaring the value we asked for would describe cells holding something else, so no fill is
offered and the border stays undeclared.

The declared sentinel of a well-formed raster is unchanged: a band that already declares a storable value keeps
it, its data is never read to make the decision, and the warp options it produces are the ones it produced
before.

**A crop can now come back larger, for any raster whose cells come close to its sentinel.** Hard change, silent,
and unrelated to whether a fill was derived. The trim that removes wholly-excluded rows and columns asked
`is_no_data`, whose operational `rtol` of 0.001 treats everything within a part per thousand of the sentinel as
no-data; it now asks `is_stored_no_data`, the tolerance the storage forces. Cells that merely lie near the
sentinel are data again, so fewer rows qualify for removal and the result only ever grows:

| `float32` declaring `-9999`, border holding `-9995` | Before | After |
|---|---|---|
| `crop(mask=polygon)` | 2x2 | 6x6 |
| `crop(bbox=…)` | 2x2 | 6x6 |

The old shape was reached by deleting real observations — elevation, depth and scaled-reflectance products sit
in exactly that window — so the new one is the correct answer. But code that indexes, reprojects or asserts
against a crop's shape will see it change. It applies to both crop routes and to bands with an ordinary,
storable, declared sentinel.

**`create_from_array` is now `from_array`, and takes a `GeoReference`.** Hard change, no deprecation alias — the
old name and the old flat keywords are gone. The same rename applies to `MeshDataset.create_from_arrays` ->
`from_arrays` (still plural: it takes three arrays, not one).

The four flat georeferencing keywords are replaced by one `geo_ref` argument, and `driver_type` is gone
entirely — the driver is now derived from the path extension:

```python
# Before
Dataset.create_from_array(arr, geo=GEO, epsg=4326)
Dataset.create_from_array(arr, top_left_corner=(0, 10), cell_size=0.05)
Dataset.create_from_array(arr, driver_type="GTiff", path="out.tif")
Dataset.create(cell_size=0.05, rows=r, columns=c, dtype="float32", bands=1,
               top_left_corner=(0, 10), epsg=4326)
Dataset.create_empty(rows, cols, geo=GEO, epsg=4326, driver_type="MEM")
MeshDataset.create_from_arrays(node_x, node_y, faces)

# After
from pyramids.dataset import Dataset, GeoReference

Dataset.from_array(arr, geo_ref=GeoReference(geo=GEO, epsg=4326))
Dataset.from_array(arr, geo_ref=GeoReference(top_left_corner=(0, 10), cell_size=0.05))
Dataset.from_array(arr, geo_ref=GeoReference(geo=GEO), path="out.tif")  # driver from the extension
Dataset.create(rows=r, columns=c, dtype="float32", bands=1,
               geo_ref=GeoReference(top_left_corner=(0, 10), cell_size=0.05, epsg=4326))
Dataset.create_empty(rows, cols, geo_ref=GeoReference(geo=GEO, epsg=4326))
MeshDataset.from_arrays(node_x, node_y, faces)
```

The module-level `pyramids.netcdf.engines.variables.create_from_array` is renamed `from_array` too. It carries
no underscore but is an engine internal — reach it through `NetCDF.from_array`, its public facade.

`GeoReference` is importable from `pyramids.dataset`, `pyramids.netcdf` and
`pyramids.netcdf.array_options` — all three resolve to the same class.

**Why there is no alias.** The signature and the name were both changing; keeping the old spelling working would
have meant migrating twice. Both failure modes are loud — the old name raises `AttributeError`, a flat keyword
raises `TypeError` — and because `NetCDF.from_array` now declares its real parameters instead of
`*args, **kwargs`, **mypy catches both statically**, which the old facade prevented.

**`driver_type` removed from `create_from_array` and `create_empty`.** `path` alone decides memory-vs-disk, and
the extension names the format, so the parameter could only agree with `path` or contradict it. `path=None`
gives an in-memory raster; `path="out.tif"` a GTiff; `path="out.nc"` a netCDF — the last of which was rejected
on *both* routes before: the default `driver_type="MEM"` by the `.tif` suffix check, and an explicit
`driver_type="netcdf"` by the unconditional `COMPRESS=LZW` the netCDF driver refuses. Removing the parameter
*and* gating that option is what makes it work. Creation `options` still require a `path`, which is the
invariant the old `driver_type="GTiff"` guard was really enforcing.

Formats that GDAL can only write by copy (`.png`, `.jp2`) now raise `FileFormatNotSupportedError` naming the
extension and the driver, instead of failing inside GDAL. An extension the driver catalog does not know still
raises `DriverNotExistError`.

**`merge_rasters` and `stack_bands` now refuse write-by-copy-only destinations.** Both have two internal
write paths and only one of them can produce such a format, so accepting it would make the destination's
legality depend on `method` (or on whether the inputs share a dtype) — the same defect as letting an
unrelated argument pick the format. Both take the stricter answer, which refuses `.png`, `.jpg` / `.jpeg`,
`.jp2` / `.j2k`, `.asc` and `.vrt`. The one this costs is **`.asc`**, which `merge_rasters` could write
before through its z-order (`method="first"` / `"last"`) path. Write a GTiff and convert it.

**`Dataset.to_file` now accepts more extensions, and one of them can lose data.** This method is untouched by
the rename, but it reads the same driver catalog, so correcting the catalog's extension rows widened what it
accepts. `.tiff`, `.png`, `.jpg`, `.jpeg`, `.img`, `.jp2` and `.j2k` previously raised
`DriverNotExistError` and now write a
file. The sharp case is dtype. PNG and JPEG store 8-bit data, so a float32 raster written to `.png` is
converted to `Byte` — values clipped, fractional parts gone. GDAL reports that only as a `RuntimeWarning`, so
pyramids now raises it to a `DtypeNarrowingWarning` naming both dtypes and the driver. JPEG2000 is stricter
still: `.jp2` / `.j2k` accept only their own dtypes and **raise** rather than converting, so a float32 raster
there warns and then fails with `FailedToSaveError` — write those from a `uint8` / `int16` source.

```python
import warnings
from pyramids.errors import DtypeNarrowingWarning

warnings.simplefilter("error", DtypeNarrowingWarning)   # make the conversion fail loudly
```

Note the deliberate asymmetry with the constructors: `to_file("x.png")` writes (PNG supports `CreateCopy`)
while `from_array(path="x.png")` raises `FileFormatNotSupportedError` (PNG does not support `Create`). Whether
a format is reachable depends on how the call writes, not only on the extension.

**You can no longer name a driver whose extension the catalog does not list.** This is the one capability the
`driver_type` removal costs. On `main`, `driver_type="EHdr", path="out.bil"` worked; now `.bil` raises
`DriverNotExistError` and there is no escape hatch. If you need a format the catalog does not carry, write a
GTiff (or build in memory) and convert, or open an issue asking for the extension to be added. Sibling spellings
of a catalogued format now resolve alike: `.tiff` as well as `.tif`, `.nc4` as well as `.nc`, `.jpg` as well as
`.jpeg`, and `.j2k` as well as `.jp2`. Resolving is not the same as being writable by these constructors: all
four JPEG/JPEG2000 spellings resolve and are then refused with `FileFormatNotSupportedError`, because they are
write-by-copy-only formats. (`.jpeg` did not resolve on `main` at all — the catalog carried it with a leading
dot, so the lookup never matched.)

**`Dataset.create` no longer requires a CRS.** `epsg` was a required positional; omitting it raised
`TypeError`. It is now a field of `geo_ref` defaulting to `4326`, so a call that says nothing about the
CRS silently stamps WGS 84 instead of refusing. `from_array` and `create_empty` always behaved this way —
only `create` changes, and it changes from "state the CRS" to "we assume WGS 84". Pass `epsg` explicitly,
or `GeoReference(..., epsg=None)` for a deliberately CRS-less raster.

**`Dataset.create`'s positional order changed, and its CRS handling widened.** `cell_size` is gone from slot 0,
so `rows` and `columns` each shift up one — and `geo_ref` is keyword-only, so a ported positional call that still
passes a geo-reference positionally fails loudly with `TypeError` rather than silently misreading its arguments.
Separately, `create` used to take
`epsg: int` straight through `sr_from_epsg`; it now shares the helper the other constructors use, so
`GeoReference(epsg=None)` yields a raster with no CRS, and non-EPSG CRS strings are accepted.

**`create` and `create_empty` both make `geo_ref` optional.** A header-only allocation often does not
care where it sits, so omitting `geo_ref` — or passing one that carries no transform at all, such as
`GeoReference(epsg=3857)` — keeps the identity transform. (`from_array`, which wraps a concrete array, still
requires a transform.) A *partially* specified reference is not covered by that convenience: a
`top_left_corner` without a `cell_size` (or the reverse) raises, rather than silently discarding the half you
supplied.

**`create_empty` is now a deprecated alias of `create`.** The two were near-duplicate dimensions-first
factories; `create` is now the single factory, having absorbed `create_empty`'s optional `geo_ref`, its
`options` parameter, and its out-of-core sparse/tiled/BigTIFF GTiff defaults. `create_empty(rows, cols, ...)`
still works but emits a `DeprecationWarning` and forwards to `create` (its `cols` argument is spelled `columns`
on `create`); it will be removed in a future release. Migrate `Dataset.create_empty(r, c, ...)` to
`Dataset.create(r, c, ...)`.

**`Dataset.create` now stamps a no-data sentinel by default.** `no_data_value` defaulted to `None` (no sentinel
stamped, so a GTiff's unwritten cells read back as driver garbage / 0); it now defaults to
`DEFAULT_NO_DATA_VALUE`, so a bare `create(rows, columns)` stamps the sentinel and unwritten cells read back as
no-data. Pass `no_data_value=None` to opt out (a GTiff target then emits a `NoDataSentinelWarning`).

**`RasterLike` and `RasterBase` changed shape.** `create_from_array` is `from_array` on the
`pyramids.base.protocols.RasterLike` protocol and on the `RasterBase` ABC; `bands_values` is gone, and
`variable_name` moved down to `NetCDF`, where it actually applies. If you subclass `RasterBase`, rename your
override and adopt the new signature. `RasterLike` is `@runtime_checkable`, so this one bites at runtime too: an
`isinstance(obj, RasterLike)` guard on a stale duck type carrying `create_from_array` flips from `True` to
`False` and silently takes the else-branch, rather than raising anywhere you can see it.

**`pyramids.netcdf.array_options.GeoTransform` is gone**, with no re-export. It was a local alias for the plain
6-tuple, and `pyramids.dataset.GeoTransform` is a richer `NamedTuple` of the same shape but a different type, so
re-exporting that under the old name would have silently changed what the name meant. If you imported the alias
for annotation, use `pyramids.base.georeference.GeoTransformTuple` (the structural 6-tuple) or the
`pyramids.dataset.GeoTransform` NamedTuple — whichever you actually meant.

**`NetCDF.from_array` returns a `Container`.** It always did; the annotation said `NetCDF`. `Container` adds no
public API over `NetCDF`, so nothing changes at runtime — the type is just honest now.

**`create_overviews` now refuses a plain VRT whose description is not a path.** It raises `OverviewTargetError`
instead of returning normally. That is a new exception, importable as
`from pyramids.errors import OverviewTargetError`, which subclasses `ValueError`,
so an existing `except ValueError` around the call keeps catching it — catch the new type to tell "this dataset
can never work" apart from "these arguments were wrong". `recreate_overviews` raises it for the same shape, where
it previously reported a misleading `ReadOnlyError` advising a reopen that a handle with no path cannot perform —
or, when the VRT exposed **no** levels at all, returned normally with a `UserWarning` saying to call
`create_overviews()` first. That advice is now refused too, so a pipeline that called `recreate_overviews()`
defensively across a mix of handles and ignored the warning goes from a silent no-op to a raise.
A plain VRT owns no pixel storage, so GDAL can only write its overviews to an external `.ovr`
sidecar named after the dataset description — and when that description is not a path, the sidecar landed as a
file called literally `.ovr` in the process's working directory, attached to nothing, while the levels the handle
was already exposing were dropped. The call reported success and silently did neither thing it promised.

Three descriptions are refused: an empty one, a blank one, and any that begins with `<` once stripped — in
practice an inline VRT XML document passed to `Dataset.read_file(...)`, which previously surfaced as a raw GDAL
`RuntimeError` naming a file whose name was the whole document. No real path starts with `<`.

These calls hand back such a handle, and so start raising:

- `Dataset.get_overview_dataset(...)` — **only** its lazily described form, taken when the parent can be reopened
  by name. When the parent cannot be (a `from_array` raster, for instance), the method materialises a
  `MEM` level instead, and that still builds.
- anything wrapping a `gdal.Translate(..., format="VRT")` or `gdal.BuildVRT("", ...)` result kept in memory.
- `NetCDF.get_variable(...)` when the classic view comes back in **index space** — an irregularly spaced
  coordinate defeats the geotransform guess, and the view is then wrapped in a plain pathless VRT. A view over a
  regular grid is not VRT-wrapped and is unaffected.
- `Dataset.wrap_longitude()` on a **file-backed** source, whose lazy roll is a plain pathless VRT. On an
  in-memory source the roll is a `MEM` raster and is unaffected. This one previously produced the damage above
  verbatim — a stray `.ovr` and no levels — so the refusal is a fix, not a regression.
- `Dataset.to_zarr(..., overview_factors=[...])` on any handle the refusal covers, since it builds the pyramid
  levels through `create_overviews`. The target is checked pre-flight, so the call leaves no store behind, and
  before the `compute` argument, so a call that is also `compute=False` reports the refusal rather than the
  `ValueError`. Without `overview_factors` the refusal does not apply; a description-less VRT then fails where
  it always did, in `to_zarr`'s base-array write.

Write the view out first and build the overviews on the saved raster:

```python
view.to_file("level.tif")
view.close()  # on Windows an open handle keeps the parent file locked
saved = Dataset.read_file("level.tif", read_only=False)
saved.create_overviews(overview_levels=[2, 4])
```

Unaffected **by the `create_overviews` refusal**: **warped** VRTs keep their overviews in RAM and need no
sidecar. These produce one — `Dataset.warped_view(...)`, `Dataset.to_crs(...)` in its warping form,
`Dataset.crop(mask, touch=False)` with a **vector** mask, and the lazy `georeference` / `orthorectify` forms.
(`to_crs(..., maintain_alignment=True)` and `crop` with a *raster* mask are different paths: both return a `MEM`
dataset, exempt as a non-VRT rather than as a warped one.)
Tests cover `warped_view` and `to_crs`; the others are exempt by the same root-element check. A VRT with a
real path (including under `/vsimem/`) names its sidecar after that path, and `MEM` rasters are not VRTs at all.
Warped VRTs are **not** exempt from the `recreate_overviews` refusal — see the next entry.

**`recreate_overviews` now raises `OverviewTargetError` instead of `ReadOnlyError` when a VRT computes the
levels.** GDAL reports every unwritable overview target with the same `CPLE_NoWriteAccess` it uses for a
genuinely read-only dataset, so the old message told callers to reopen with `read_only=False` whenever the write
was refused. For a level a VRT computes rather than stores, that advice cannot help and often cannot even be
followed. Two shapes are affected:

- a **warped** VRT — its levels land on `VRTWarpedRasterBand`s, which are never writable. A warped view taken
  from a *writable* parent fails identically, and a pathless view has no path to reopen. `create_overviews()`
  still builds a warped view's levels; only in-place regeneration is refused.
- a **plain VRT that inherits its levels from the source** it wraps — the common
  `gdal.Translate(..., format="VRT")` or mosaic over an already-overviewed raster. GDAL serves each such level
  from an implicit read-only VRT it builds for the level, not from the handle you opened, so the read-only
  dataset in its message is one `read_only=False` cannot reach — holding the source open writable does not help
  either. Give the VRT its own sidecar with `create_overviews()`, or regenerate on the source raster instead.

The two are told apart by who owns the level: a level owned by a VRT is computed, one owned by a real raster
(the dataset itself for an internal overview, the `.ovr` GTiff for an external one) is stored.

`ReadOnlyError` is now raised only when a reopen is still worth trying — a stored level on a handle that is
itself open read-only. It is **not** a promise that reopening will succeed: a VRT serving an explicit
`<Overview>` owns a real, on-disk-writable `.ovr`, yet GDAL opens VRT sources read-only and refuses however the
parent was opened. What has changed is that a dataset **already open for writing** never gets told to reopen —
that shape now raises `OverviewTargetError` too, since the access mode demonstrably is not the blocker.

**`file_i` counts only real files, refuses a negative index, and now works for a tar.** Hard change, silent for
zip and loud for tar. `file_i` is public on `Dataset.read_file` and `NetCDF.read_file`, and it selects a member
of a compressed archive. Three behaviours moved. Measured on a zip and a tar each holding a `sub/` directory
entry, `sub/a.asc` and `b.asc`:

| Call | Before | After |
|---|---|---|
| zip, `file_i=0` | `.../probe.zip/sub/` — the **directory** entry | `.../probe.zip/sub/a.asc` |
| zip, `file_i=1` | `.../probe.zip/sub/a.asc` | `.../probe.zip/b.asc` |
| zip, `file_i=2` | `.../probe.zip/b.asc` | `FileFormatNotSupportedError` naming the count and members |
| zip, `file_i=-1` | `.../probe.zip/b.asc` — Python's from-the-end | `FileFormatNotSupportedError` |
| zip, `file_i=-5` | `IndexError: list index out of range` | `FileFormatNotSupportedError` |
| tar, any `file_i` | `/vsitar/<archive>` — the index was **ignored** | the member at that index |

- **Directory entries no longer consume an index.** A zip written with explicit directory entries shifted every
  member by one and made `file_i=0` name a directory GDAL cannot open. If you compensated by adding one, remove
  the adjustment.
- **A negative index is refused rather than counted from the end.** `file_i=-1` never meant "the last member" —
  it happened to work through Python's list indexing while `-5` raised a bare `IndexError` from the same line.
  Both now raise `FileFormatNotSupportedError`, which names how many members the archive holds and lists them.
  To read the last member, pass its index: `len(members) - 1`.
- **A tar now honours `file_i` at all.** Every index resolved to the bare `/vsitar/<archive>` path before, and
  GDAL picked a member itself. A tar read that relied on that pick can now land on a different file — pass the
  index you want, or open the member path directly.

**`to_zarr` writes the band's sentinel as the array's `fill_value`.** Hard change, silent, and it changes bytes
on disk. The store's array metadata carried `fill_value: 0.0` regardless of the raster's no-data, which was
recorded only in a pyramids-specific `no_data_value` attribute. It now carries the real sentinel, in both the
Zarr `fill_value` slot and a CF `_FillValue` attribute. Written from a `float32` raster whose no-data is
`-9999.0`:

```text
# Before                                    # After
data/zarr.json  fill_value = 0.0            data/zarr.json  fill_value = -9999.0
attrs: no_data_value = [-9999.0]            attrs: _FillValue = -9999.0, no_data_value = [-9999.0]

Dataset.read_file(store).no_data_value      Dataset.read_file(store).no_data_value
  -> (0.0,)                                   -> (-9999.0,)
```

The cell values are untouched — only the declared sentinel moved — so pyramids reading its own store back is
the fix: the raster's no-data survives the round trip instead of being replaced by `0.0`. The cost is borne by
every other reader. Any consumer that honours the Zarr `fill_value` or the CF `_FillValue` — zarr-python and
GDAL do, and so does anything layered on them — reads `-9999.0` from a store written by the new version where
it read `0.0` from one written by the old, and masks accordingly. Stores already on disk are unaffected until
they are rewritten. If a downstream pipeline depended on `0.0` being the fill value, rewrite the store or set
the reader's fill explicitly.

**No-data masking in the analysis engine now takes its tolerance from the band's dtype.** Hard change, silent.
`count_domain_cells`, `apply`, `fill`, `footprint`, `plot_histogram` and `to_image` all ask one question — does this
cell hold the band's no-data sentinel — and each asked it with a *relative* tolerance of its own: `rtol=1e-3` in
`count_domain_cells` and `apply`, `1e-6` in `fill`, `1e-5` in the two renderers. So one band could be counted one way
and drawn another, and every one of them discarded ordinary cells that merely lay near the sentinel. A relative
window scales with the sentinel: `rtol=1e-3` around `-9999` masks everything down to `-10009`, and `rtol=1e-5` around
an `int32` sentinel of `2e9` masks everything within `20 000` of it.

The tolerance is now the band's own — none at all for an integer or boolean band, whose sentinel is stored exactly,
and single precision's `eps` (about `1.2e-7` relative) for a floating band of any width, which is the slack a
sentinel picks up passing through `float32` storage or a driver's decimal text. `numpy.isclose`'s default
`atol=1e-8` is dropped with it, so a sentinel of `0` no longer swallows genuinely small cells.

Two consequences of "the band's own" worth stating, because the obvious reading of each is the wrong one:

- **The float tolerance does not narrow further for a wide band, and does not widen for a narrow one.** It is
  single precision's `eps` for `float16`, `float32` and `float64` alike. Taking each dtype's own `eps` would
  make a `float16` band the loosest of the three — one ULP of half precision is `9.8e-4`, a window of `±9.8`
  around a `-10000` sentinel, which swallows both of that sentinel's neighbouring representable values.
- **An integer sentinel is compared as an exact integer, not through a `float`.** That matters only at the
  64-bit limits, where it is the whole answer: `float(2**63 - 1)` rounds *up* past `int64`'s maximum, so a band
  whose sentinel is its own dtype maximum would be judged unable to hold it and mask nothing at all — with
  `fill` then overwriting the very cells it was told to leave alone. A 64-bit maximum is a sentinel a caller
  reasonably declares, and the one a crop derives for a band that has none, so this is a path a 64-bit raster
  reaches rather than a corner of one.

For a caller, a cell within ~0.1% of the sentinel that used to be no-data to `count_domain_cells` / `apply` is now
data; nothing that was masked before is unmasked *less* accurately, the change only ever keeps cells. On the test
suite's own rasters nothing moves at all — all 473 fixture bands carrying a concrete sentinel (of 519 scanned)
mask identically under the old rule and the new one — so this surfaces only on data that holds values close to its
own sentinel. Ask `pyramids.base._domain.is_no_data(arr, nodata, rtol=...)` directly if you want the old, looser
window.

**`RasterBase.get_x_lon_dimension_array` / `get_y_lat_dimension_array` are removed.** Hard change. They were thin
wrappers over `GeoTransform.x_axis` / `GeoTransform.y_axis`; use those directly instead — e.g.
`ds.transform.x_axis(ds.columns)` and `ds.transform.y_axis(ds.rows)`, or `GeoTransform(*geo).y_axis(rows)` when you
hold a bare geotransform. Two behaviour differences to know when you switch:

- **The axis honours the signed step.** `x_axis` / `y_axis` read the signed `geotransform[1]` / `geotransform[5]`,
  so a positive `geotransform[5]` (south-up) ascends where the old `get_y_lat_dimension_array` forced a descending
  axis (it negated its argument and documented it as a *positive* pixel height). A caller that passed
  `abs(geotransform[5])` must now pass the signed value. This is what fixes `Dataset.y` / `Dataset.lat` reporting
  coordinates outside a south-up raster's extent, and `Dataset.bbox` is likewise normalised now (always
  `[min_x, min_y, max_x, max_y]`, no longer inverted for a south-up or east-left grid). The common north-up case
  is unchanged.
- **Values can differ in the last ULP.** The axis is `origin + (index + 0.5) * step`, not a repeated element-wise
  addition, so a printed coordinate can move (`10.35` where the walk produced `10.350000000000001`). Compare axis
  arrays with `numpy.allclose`, not `==` or a repr.

### 0.48.0

**`recreate_overviews` now rebuilds a band's levels in one cascading pass.** Each deeper level is decimated from
the level above rather than from the full-resolution band, matching what `create_overviews` (`BuildOverviews`)
has always done — previously `recreate_overviews` rebuilt every level directly from the source. Nothing warns;
the call still succeeds.

Level 0 is unaffected. A level >= 1 keeps its previous values only where the resampling survives being applied
twice:

- `nearest` — unchanged everywhere; GDAL does not cascade it.
- `average`, `rms` — unchanged on a floating-point band with no no-data value. An integer band picks up per-level
  rounding of up to 1 DN, and a no-data gap changes the result regardless of dtype.
- `cubic`, `cubicspline`, `bilinear`, `lanczos`, `gauss`, `mode` — changed on ordinary data. `mode` can move by
  whole classes, because the mode of modes is not the mode.

There is no way to get the old per-level values back: no API rebuilds a deep level directly from the source any
more. If your pipeline depends on them, rebuild the levels you need yourself from
`Dataset.read_array()` and write them out.

### 0.47.0

**Operations that need a CRS now refuse instead of assuming one.** Each raises `CRSError` naming the operation
and how to fix it, where previously the missing CRS was silently filled in with WGS 84:

- `Dataset.to_crs(...)` — reprojection has no source frame to warp from.
- `Dataset.align(...)` — both the receiver and the reference must carry a CRS; two rasters that both report
  `epsg is None` are no longer treated as matching.
- `Dataset.crop(bbox=...)` / `NetCDF.crop(bbox=...)` without an explicit `epsg=`.

**A cube with no CRS no longer writes a fabricated one.** Previously both writers recorded `4326` and a WGS 84
WKT, claiming a projection the data never had. Now:

- `to_zarr` records `epsg: 0` with an empty `crs_wkt`. Readers should treat that pair as "no CRS";
  `geobox_crs()` does.
- `to_netcdf` **omits** both attributes entirely, since a NetCDF has no geobox slot to put a null in.

On read, a NetCDF's `crs_wkt` / `epsg` root attributes are adopted only when written beside the `GeoTransform`
the same writer emits, so a stray attribute in a third-party file no longer defines the CRS.

**`read_part(bbox=...)` and `point(...)` changed their default CRS, for every raster.** `bbox_crs` /
`point_crs` used to default to `4326`, so an unqualified bbox or point was interpreted as lon/lat and
reprojected into the raster's CRS. They now default to `None`, meaning "already in the raster's own
coordinates", and nothing is transformed. On a raster that is not in EPSG:4326 this changes which pixel an
unqualified call reads.

- To keep the old behaviour, pass the CRS explicitly: `ds.read_part(bbox, bbox_crs=4326)`,
  `ds.point(x, y, point_crs=4326)`.
- To read in the raster's own coordinates — usually what you want — leave it out.

Neither method refuses a raster with no CRS, so a windowed read of an ungeoreferenced raster keeps working.
Passing an explicit `bbox_crs` / `point_crs` against a raster that has none raises `CRSError`, rather than being
ignored: there is no frame to transform into.

## feature

### unreleased

**`FeatureCollection.from_wfs` and `from_ogc_features` accept an antimeridian bbox.** Same change as the raster
readers, for the same reason, and with the same caveat about a transposed longitude pair no longer being caught.
The vector side has a sharper motivation, though: a wrapping rect handed to OGR whole does **not** raise. It is
silently normalised into its complement, so a filter written as `(170, -10, -170, 10)` — the 20 degrees around
Fiji — quietly returned the other 340 degrees of the planet. The bbox is now split at the seam, each half
requested on its own, and the two results merged with duplicates removed.

- **A wrapping bbox costs two requests.** A non-wrapping one still costs exactly one; the split is a no-op for it.
- **Duplicates are removed by geometry and attributes, never by FID.** A feature that straddles the seam comes
  back from both halves, and servers assign FIDs per request, so the same feature can arrive under two different
  ids — keying on the FID would drop real features rather than duplicate ones. Matching on the geometry's WKB
  plus the attribute values is what actually de-duplicates it. The accepted cost: two rows the source genuinely
  holds twice, identical in geometry *and* in every attribute, are indistinguishable and collapse to one. This
  only applies to a wrapping bbox — a single-request read is passed through untouched.
- `FeatureCollection.fishnet` still refuses a wrapping bbox. Its bounds are in the target `crs`, which may be
  projected and so has no seam; there is no coherent column numbering across a wrap; and a cell containing ±180
  would have to be a `MultiPolygon`.

**`pyramids.feature.bbox` no longer carries `Transformer` and `crs_from_user_input`.** Both were incidental
re-exports — names the module imported to implement `transform`, never advertised in its docs or `__all__`. The
reprojection itself moved down to `pyramids.base._bbox` so `pyramids.base` could stop importing `pyramids.feature`
(and, with it, geopandas), and its imports went with it. Nothing that the module documents changed:
`from pyramids.feature.bbox import Bbox, transform` still works and returns the same objects as before.

If you imported either name *through* `pyramids.feature.bbox`, import it from its own home instead:

```python
from pyproj import Transformer
from pyramids.base.crs import crs_from_user_input
```

## cli

### unreleased

**The CLI now follows one `pyramids <domain> [<subsystem>] <verb>` convention — the flat top-level verbs were
removed.** Hard change, no deprecation shim: every command that used to sit at the top level now lives under a
domain group, and the large families gained a subsystem level. Run `pyramids <group> --help` to see a group's
subcommands, and `pyramids completion …` to refresh shell completion for the new nested paths.

The move is mechanical — prefix the domain group (and, in the big families, the subsystem). The structural map:

| old | new |
|---|---|
| `pyramids info\|bounds\|warp\|merge\|sample\|convert\|calc\|render\|rasterize\|georeference\|… <args>` | `pyramids raster <verb> <args>` |
| `pyramids to-<fmt> …` (cog, zarr, xyz, polygons, image, dataframe, stac-item, terrain-rgb, …) | `pyramids raster export <fmt> …` |
| `pyramids from-<src> …` (bytes, dataframe, points, point-arrays, band-files, archive, zarr) | `pyramids raster import <src> …` |
| `pyramids cog create\|validate\|info …` | `pyramids raster cog create\|validate\|info …` |
| `pyramids vector <verb>` (non-core: buffer, intersection, voronoi, export parquet, …) | `pyramids vector <inspect\|geom\|overlay\|tess\|export\|import> <verb>` |
| `pyramids nc <verb>` (non-core: time-values, isel, polyfit, export zarr, plot render, …) | `pyramids nc <inspect\|vars\|select\|calc\|export\|import\|plot> <verb>` |
| `pyramids mesh <verb>` (non-core: slope, read-all, export zarr, …) | `pyramids mesh <read\|inspect\|select\|export\|analysis\|interp\|plot\|attrs\|join> <verb>` |
| `pyramids collection to-file\|to-cog\|to-netcdf\|to-zarr\|to-kerchunk …` | `pyramids collection export file\|cog\|netcdf\|zarr\|kerchunk …` |
| `pyramids apply\|run …` | `pyramids process apply\|run …` |
| `pyramids tools` / `pyramids tool <name>` | `pyramids process tool list` / `pyramids process tool show <name>` |

Core verbs stay at each domain's root and are **not** prefixed with a subsystem: `vector info\|bounds\|convert\|
reproject\|clip`, `nc info\|groups\|get-group\|list-vars\|extract\|sel\|crop`, `mesh info\|extract\|convert`, and the
`collection` reductions/transforms (`info`, `reduce`, `resample`, `merge`, `reproject`, `crop`, `align`).

Several verbs were also renamed to match the Python API as they moved (naming audit CLI-1/2/3/4/6):

| old | new | why |
|---|---|---|
| `pyramids get-meta-data` | `pyramids raster get-metadata` | finish the `#1462` hyphenation cleanup |
| `pyramids clip` (raster) | `pyramids raster crop` | match `Dataset.crop`; frees the `clip` token |
| `pyramids overview` | `pyramids raster overview create` | noun-verb pair with `recreate`, matching `Dataset.create_overviews` |
| `pyramids recreate-overviews` | `pyramids raster overview recreate` | matches `Dataset.recreate_overviews` |
| `pyramids collection stats` | `pyramids collection reduce` | it is a time reduction, not band statistics (`--reduce <op>` still names the op) |
| `pyramids mesh sel-time[-range]` | `pyramids mesh select isel-time[-range]` | track the positional-selection method rename |

The deprecated `pyramids overlay` verb (a `0.70`-era alias of `zonal-stats`) is **removed** — use
`pyramids raster zonal-stats <raster> --classes <class_raster>`.

**Export/import prefix dropped, and two doubled verbs renamed (a consistency follow-up).** To match
`raster export`/`import`, the redundant `to-`/`from-` prefix is gone from `mesh export` / `mesh read`, and the
single `nc io` and `vector io` subgroups are each split into `<domain> export` (writers) /
`<domain> import` (readers):

| old | new |
|---|---|
| `pyramids mesh export to-<fmt> …` (to-file, to-zarr, to-crs, …) | `pyramids mesh export <fmt> …` |
| `pyramids mesh read from-<src> …` (from-arrays, from-zarr, …) | `pyramids mesh read <src> …` |
| `pyramids nc io to-<fmt> …` (to-dataframe, to-zarr, to-kerchunk, …) | `pyramids nc export <fmt> …` |
| `pyramids nc io from-<src> …` (from-dataframe, from-dict) | `pyramids nc import <src> …` |
| `pyramids nc io open-mf\|concat\|merge …` | `pyramids nc import open-mf\|concat\|merge …` |
| `pyramids nc io convert\|combine-kerchunk …` | `pyramids nc export convert\|combine-kerchunk …` |
| `pyramids vector io to-<fmt> …` (to-parquet, to-json, to-feather, to-mvt, …) | `pyramids vector export <fmt> …` |
| `pyramids vector io from-<src> …` (from-xyz, from-features, from-featureserver, …) | `pyramids vector import <src> …` |
| `pyramids vector io read-parquet\|read-gpx …` | `pyramids vector import parquet\|gpx …` |
| `pyramids nc plot plot …` | `pyramids nc plot render …` |
| `pyramids vector overlay overlay …` | `pyramids vector overlay apply …` |

**Rarely-one-shot primitives moved under a per-domain `advanced` subgroup.** To keep each domain's help focused
on the verbs people actually run, low-level power-user primitives (internal tile/overview reads, array/coord/dim
mechanics, geometry micro-ops, low-level accessors) now live under `pyramids <domain> advanced <verb>` — e.g.
`raster read-part` → `raster advanced read-part`, `nc squeeze` → `nc advanced squeeze`, `vector force-2d` →
`vector advanced force-2d`, `mesh get` → `mesh advanced get`. The capability is unchanged; only the path moved
(hard move, no alias). Run `pyramids <domain> advanced --help` to list a domain's primitives.

`pyramids --help` lists the groups (`raster`, `vector`, `nc`, `collection`, `stac`, `fetch`, `mesh`, `process`,
`completion`, `plugins`); an unknown subcommand prints a "did you mean …?" suggestion.

**`pyramids raster calc` refuses inputs that do not share the first input's grid.** Hard change — it used to let the
bound names broadcast against each other and wrote the answer on the first input's grid, a georeferenced result
to a question the inputs never agreed on. Reproject them onto a common grid first (`pyramids raster reproject`). An input carrying
no CRS tag at all is compared on its pixel grid alone, so an untagged mask or QA layer sitting on the template's
cells is still accepted.

**`pyramids raster calc` preserves a rotated or anisotropic geotransform.** Bug fix, silent before. The output was
rebuilt from the template's top-left corner and cell size, which collapses to a north-up square-pixel grid: an
input at `(100, 2, 0.5, 200, 0.25, -3)` was written out as `(100, 2, 0, 200, 0, -2)`, with its skew zeroed and
its y-resolution changed. The whole geotransform is now copied. The output's no-data value is unchanged — still
`-9999` whatever the inputs declare, falling back per dtype exactly as before when `-9999` is out of range (`255`
for `uint8`, `65535` for `uint16`).

**The CRS-reprojection verb is now spelled `reproject` in every domain (#1883).** Soft change with a
deprecation shim: `raster warp`, `vector warp`, and `mesh export crs` are renamed to `reproject`, matching
`collection reproject` which already used it. The old spellings still work but print a one-line deprecation
notice on stderr and forward to the new verb. `raster advanced warped-view` is unchanged — it is a distinct
lazy/windowed variant, not the plain reproject.

| old | new |
|---|---|
| `pyramids raster warp …` | `pyramids raster reproject …` |
| `pyramids vector warp …` | `pyramids vector reproject …` |
| `pyramids mesh export crs …` | `pyramids mesh export reproject …` |

If you set per-command defaults in a `pyramids.yaml`, rename the config section too: defaults are keyed by the
literal `<group>.<command>` path, so a section under the old verb (`vector: {warp: …}`, `mesh: {export: {crs:
…}}`) keeps applying only to the deprecated alias. Move it under the new verb (`vector: {reproject: …}`) once you
switch the command, or the default silently stops taking effect.

**`pyramids raster create-empty` is deprecated in favour of `raster create` (#1882).** Soft change with a
deprecation shim. `create-empty` only ever differed from `create` by allowing the placement to be omitted and
defaulting `--bands`/`--dtype`; `Dataset.create` already allocates sparse/tiled/BigTIFF out-of-core for a `.tif`
path, so there was never a separate "header-only" path. `create` now makes placement optional and defaults
`--bands` to 1 and `--dtype` to `float32`, absorbing everything `create-empty` did; `create-empty` warns on
stderr and forwards (its only spelling difference, `--cols`, maps to `--columns`).

| old | new |
|---|---|
| `pyramids raster create-empty --rows R --cols C …` | `pyramids raster create --rows R --columns C …` |

As with the reproject rename, a `pyramids.yaml` section keyed `raster: {create-empty: …}` only applies to the
deprecated alias — move it under `raster: {create: …}` when you switch the command.

**`process run` and `stac download` no longer replace earlier output unasked.** Hard change, no warning: a script
that re-runs either command into the same `--out` now exits 1. Pass the new `--overwrite` flag to keep the previous
behaviour.

- `pyramids process run` refuses a non-empty `--out` directory and an existing `--manifest`, before the batch starts.
- `pyramids stac download` refuses an `--out` that holds an `item-collection.json`, the file written once every asset is
  down. A download that failed part-way has no such file, so it still resumes without the flag.

**A `KEY=VALUE` token that is not one is refused.** Hard change, no warning. Every option that takes such tokens now
wants an `=` with something before it, and says so in the same words, such as `--tag expects KEY=VALUE, got 'x'`.

- `pyramids raster edit-info --tag x` exits 1 and leaves the file as it was. It used to exit 0 without storing a tag.
  `--tag x=` is still accepted, and clears the tag.
- A token with nothing before the `=`, such as `--item =v` of `raster set-metadata`, `--map =v` of
  `nc advanced rename-dims` or `--data =v` of `mesh read arrays`, used to be passed on with an empty name.

**A config file no longer sets an option of which exactly one must be typed.** These are `--size` and `--resolution` of
`fetch wms`, `--bbox` and `--mask` or `--vector` of the crop and clip commands, `--interval` and `--fixed-levels` of
`raster contour`, and `--n` and `--step` of `raster advanced transect`. The command line had to name one of them in any
case, so a configured one could only get in its way.

### 0.47.0

**`pyramids calc` refuses a first input with no CRS.** The result cannot be georeferenced and pyramids will not
stamp a default; set a CRS on the input first. `pyramids raster georeference` is unaffected — its GCPs and `--gcp-crs`
replace the georeference wholesale.

## netcdf

### unreleased

**The methods of a raster work on every variable of a store, or say that they need one.** A store has the engines of a
raster, and most of their methods failed on it with an unclear error, or gave an empty table
([#2161](https://github.com/serapeum-org/pyramids-core/issues/2161)).

- These change the data or the grid, and give a store with every variable changed: `analysis.apply`, `combine`,
  `fill_domain`, `fillna`, `round`, `astype` and `sieve`, `spatial.crop`, `resample`, `to_crs`, `align` and
  `wrap_longitude`, `sortby`, and the operators, such as `nc * 2` and `nc_a - nc_b`. Two stores are combined by the
  names of their variables. An operation on the values leaves the 2-D coordinates of a curvilinear grid and the quality
  flags as they are. `analysis.clip`, which worked on a store before, cut them off as well.
- All others raise a `ValueError` that names a variable to use. Some of them used to answer: `analysis.stats()`,
  `analysis.sample(...)`, `cog.point(...)` and `bands.checksum()` with an empty result, `spatial.same_grid(...)` with
  `False`, and `io.to_stac_item(...)` with the box of an empty raster. Call them on `nc.get_variable(name)`.
- `sortby` leaves out a series along the dimension that it sorts, such as `expver`, with a warning, for it would no
  longer fit.

**The no-data value of a store reaches its variables.** `nc.bands.change_no_data_value(new, old)` and
`nc.no_data_value = value` changed nothing in the variables of a store, and gave no error
([#2160](https://github.com/serapeum-org/pyramids-core/issues/2160)). The first now changes the label and the cells of
every gridded variable, and the second the label only, as on a raster. Both raise a `NoDataValueError` when a variable
of integers cannot hold the value, and name it. What has no grid, such as a series, is left as it is.

**A crop to a box keeps every cell that the box overlaps, as `Dataset.spatial.crop` does.** On a variable, a store and a
`DatasetCollection`, `crop(bbox=...)` kept the cells whose centre lies in the box, so the same box gave fewer cells than
on a raster ([#2159](https://github.com/serapeum-org/pyramids-core/issues/2159)). With cells of one degree and the box
`(1.6, 1.6, 4.4, 4.4)`:

```python
nc.crop(bbox=(1.6, 1.6, 4.4, 4.4), epsg=4326).get_variable("t").shape
# Before
(1, 2, 2)
# After, as for the raster
(1, 4, 4)
```

Pass `touch=False` for the cells of before. A crop to a polygon is unchanged, and so is one of a curvilinear grid.

**The rows of a Gaussian grid are where the file has them.** The steps between the latitudes of such a grid are not
quite equal. Every row was placed with the first step, so the error added up from row to row
([#2172](https://github.com/serapeum-org/pyramids-core/issues/2172)). With 128 rows of about 1.4 degrees:

```python
nc.geotransform[5]                      # the height of a cell
-1.38903                                # before, the first step
-1.40044                                # after, the mean one, as GDAL has it
nc.crop(bbox=(-1, -90, 360, 90), epsg=4326).get_dimension_values("y")[-1]
-87.479                                 # before
-88.928                                 # after, as in the file
```

So a crop far from the first row gives other rows than before, which are the ones in the box. An operation on a store
that keeps all rows, such as `isel`, `reduce` or this crop, writes the latitudes of the file. A crop of some rows, and a
file written from a single variable, have them as the mean step gives them. That is 0.017 degrees off at most in this
file. Grids with equal steps are as before.
An axis with very different steps gets their mean as well, so that its extent ends where the axis does.
`write_cog` with a `DataArray` and a GeoZarr store without a `GeoTransform` use the mean step too.

**What lies along the latitude keeps its place.** Many files store their rows from the south, and a result has them from
the north. A series on that axis, such as `lat_bnds` or a zone for each row, was copied as it was. So after `isel`,
`reduce`, `cumsum` and the others the value of the south was at the label of the north. `variables.add` did the same
with a variable between a file and a result of it. The cells are turned with the axis now.

After `crop`, `resample`, `to_crs` and `align` such a series still describes the rows of the source, for these make a
grid of their own. It lay on a dimension `lat` without labels, and was read upside down when the file stores its rows
from the north ([#2170](https://github.com/serapeum-org/pyramids-core/issues/2170)). It has an axis with the latitudes
of the source now, which is called after the name and the length of that one:

```python
made = nc.crop(bbox=(-5, 16, 25, 34), epsg=4326)     # of a file with 4 latitudes
made.dimension_names
['lat', 'nv', 'x', 'y']                              # before
['lat_4', 'nv', 'x', 'y']                            # after
made.get_variable("lat_bnds").read_array()[:, 0]     # as in the source
made.get_dimension_values("lat_4")                   # the rows that it describes
```

So look for `lat_bnds` of a result on `lat_4`, and not on `lat`. The same goes for `lon`, and for `y` and `x`.

If the latitudes name `lat_bnds` as their bounds, the result knows it as such again, as the source does. It is then no
longer in `variable_names`, nor in `variables`. Use `made.get_variable("lat_bnds")`, which works in both versions.

**The result of an operation along a dimension says what its variables are.** `isel`, `reduce`, `cumsum`, `concat` and
the others dropped the `units`, the `long_name` and the other attributes of every variable of a store, and all but the
selections did so for a single variable ([#2152](https://github.com/serapeum-org/pyramids-core/issues/2152)). They are
kept now, except where they no longer hold. A mean keeps the unit, a variance and a count do not, and a `valid_range`
goes when the values are others. `concat` and `merge` keep what all the parts say.

One list changes with it. `coordinates` and `ancillary_variables` are two of those attributes, so an auxiliary
coordinate such as `expver` in an ERA5 file, or a quality flag such as `DQF` in a GOES file, is no longer listed as a
variable of the result. It is still there, as it is in the source:

```python
store.variable_names                                  # ['t2m']
# Before
store.rolling("valid_time", 2).variable_names         # ['expver', 't2m']
# After
store.rolling("valid_time", 2).variable_names         # ['t2m']
store.rolling("valid_time", 2).get_variable("expver")  # as before
```

**A CRS that is set on a store reaches its variables.** `nc.spatial.set_crs(epsg=32636)`, `nc.epsg = 32636` and
`nc.crs = wkt` changed the store object only, so a variable, a copy and a saved file kept the CRS from before, or none
([#2155](https://github.com/serapeum-org/pyramids-core/issues/2155)). They all have it now, and `set_crs(crs="")` takes
it away from all of them. A store whose axes are in degrees still reads as EPSG:4326 after that, by its axes.

**A CRS that is set on one variable is kept too.** `t.spatial.set_crs(epsg=32636)` changed the number on the Python
object only. A copy, `t + 1`, `astype`, a GeoTIFF and others came without a CRS, or with the one of the file, and
`t.epsg = 32636` did nothing ([#2176](https://github.com/serapeum-org/pyramids-core/issues/2176)). All have it now, and
`t.crs` gives the WKT. `t.spatial.set_crs(crs="")` takes the CRS away, also from a variable whose axes are in degrees.
The store and its other variables stay as they are. The cells are not read for it, but for a variable that uses a
dimension twice.

**Two axes of one name are only joined when they have the same labels.** With `depth = [1, 2]` in the group `a` and
`depth = [8, 9]` in `b`, a result had both series on `[1, 2]`, for only dates were compared
([#2153](https://github.com/serapeum-org/pyramids-core/issues/2153)). The second one is now on a `depth_2` of its own,
and a warning says so. The same goes for `variables.add`.

**The result of an operation on a store with groups keeps the groups.** `crop`, `to_crs`, `resample`, `isel`, `reduce`
and the others gave a result whose variable was called `sensor/w` but lay at the root, so it could neither be read by
that name nor be saved ([#2140](https://github.com/serapeum-org/pyramids-core/issues/2140)). Both work now. One name
changes: a series or another array beside the grids of a group, such as `sensor/quality`, was at the root of the result
as `quality`. It is now in its group:

```python
# Before
result.get_variable("quality")
# After, as in the source
result.get_variable("sensor/quality")
```

**`variables.set` writes `units` as the unit of the variable.** With `attrs={"units": "hPa"}`, a store in memory had it
in `metadata.variables[name].attributes`. It is now in `metadata.variables[name].unit`, where a store read from a file
has it ([#2144](https://github.com/serapeum-org/pyramids-core/issues/2144)).

**A 2D mesh is read with the CRS its file declares by an EPSG code.** D-Flow FM writes the code of a projected CRS
beside `grid_mapping_name = "Unknown projected"`, and not always a `crs_wkt` as well. `MeshDataset.read_file` and
`read_all` returned such a mesh without a CRS. They now return it with the CRS
([#2119](https://github.com/serapeum-org/pyramids-core/issues/2119)). `from_xarray` finds the CRS in the same places as
`read_file`; it used to look for a WKT on a variable named `crs` only. What changes for existing code:

- **Vector input that declares a CRS is reprojected to the mesh.** This holds for the mask of `spatial.crop`, `io.burn`
  and `vector.to_geodataframe`, the points of `analysis.sample`, the zones of `pyramids mesh analysis zonal-stats` and
  the stations of `pyramids mesh analysis extract-series`. In degrees they used to be compared with metres and select
  nothing, and now they work. But a GeoJSON file that does not name its CRS counts as EPSG:4326. If you saved metres
  that way, it worked because the mesh had no CRS, and it now selects nothing. This gives no error until you write an
  empty mesh: you get no faces, no rows, or values that are `NaN`. Save the layer with its real CRS:
  `layer.set_crs(28992, allow_override=True).to_file(...)`.
- A copy of such a mesh that an earlier version saved has no CRS. `analysis.equals` and `spatial.same_grid` therefore
  say that it differs from the original. Read the original and save it again.
- `mesh.analysis.zonal_stats` does not reproject. It raises `ValueError` for zones that declare another EPSG code than
  the mesh.
- `io.rasterize_like` and `pyramids mesh extract --like` reproject the mesh to the reference raster, and raise
  `ValueError` for a raster without a CRS. They used to compare the coordinates as they were.
- **`io.to_dataset` gives the raster the CRS of the mesh.** It labelled such a raster EPSG:4326, with coordinates in
  metres.
- `spatial.to_crs`, `crop(bbox=..., epsg=...)` and the other calls that need a CRS work on such a mesh. They used to
  raise.
- If you call `spatial.set_crs` after reading, you can leave it out.

**A CRS without an EPSG code is not lost on the way.** `io.rasterize_like` did not reproject a mesh with such a CRS, and
could return an empty raster. The two commands above failed on it with "Must pass either crs or epsg". And the stations
of a series read from a mesh, a raster or a collection came without it, when they declared no CRS themselves
([#2113](https://github.com/serapeum-org/pyramids-core/issues/2113)).

**An empty mesh is not written.** `mesh.io.to_file` and `to_bytes` raise `ValueError` for a mesh without nodes, such as
the result of a crop that misses the mesh, and for a variable without time steps or layers. They used to raise
`RuntimeError: count[0] = 0 is invalid` and leave a broken file.

**`MeshDataset.drop_isel` refuses a step that does not exist.** On a mesh with three steps, `drop_isel(999)` used to
drop step 0, and `drop_isel(4)` step 1. An index outside the time axis now raises `IndexError`, as `selection.isel` and
`NetCDFBase.drop_isel` do, and `mesh advanced drop-isel` exits 1. Negative and repeated indices work as before
([#2096](https://github.com/serapeum-org/pyramids-core/issues/2096)).

`drop_isel`, `selection.isel` and `selection.isel_layer` on a mesh also refuse a true/false mask with `TypeError`. They
read `True` and `False` as positions 1 and 0, so `drop_isel([True, False, False])` dropped steps 0 and 1. Pass
`np.flatnonzero(mask)`.

**A 1D UGRID file can be read without a plugin.** `MeshDataset.read_file` on a file with a 1D mesh, such as the one
`to_file` writes for a river, used to raise `ValueError: Cannot read face_node_connectivity`. It now returns the mesh as
a `Mesh1d`, with its variables and its `network1d` branch layer
([#2099](https://github.com/serapeum-org/pyramids-core/issues/2099)). `Mesh1d.read_file` reads the topology of the same
file. What changes for existing code:

- `Mesh1d.read_file(path, driver="ugrid")` reads with the built-in reader, where it used to be refused. Without a
  `driver`, an installed plugin that claims the file still comes first.
- `MeshDataset.mesh_names` also lists a 1D mesh that no variable in the file refers to, after the others.
- **The first mesh is always the same one.** In a file with several meshes that keeps them in scalar variables, as
  D-Flow FM does, the order of the meshes changed from one run to the next, and with it the mesh that `read_file` took.
  It is now the order of the file.
- `MeshDataset.read_all` asks an installed plugin for a 1D mesh it cannot build. If none reads it, that mesh is left out
  with a warning, where one such mesh used to fail the whole file.
- A mesh that names a coordinate variable the file does not hold, such as `mesh2d_edge_x`, is read without it. It used
  to raise `RuntimeError`.

**A mesh refuses `Footprint(band=...)` and `Footprint(max_samples=...)`.** `mesh.io.to_stac_item` used to ignore both
when it outlined the data (`mode="data"`), so the item looked as if they had been applied. They now raise `ValueError`.
Remove them, and choose the data to outline with `variable_name`. A raster is not affected
([#2047](https://github.com/serapeum-org/pyramids-core/issues/2047)).

**The mesh methods follow the raster ones: gaps, time bins, names and return types.** `MeshDataset` and
`NetCDFBase` now mean the same thing by a method they share, or a guard test records why not
([#1923](https://github.com/serapeum-org/pyramids-core/issues/1923),
[#1921](https://github.com/serapeum-org/pyramids-core/issues/1921)).

These change what an existing call answers, **without a warning**:

- **A gap is never data.** `sample_line`, `sample_random`, `fill_na_spatial`, `laplace_interpolate`,
  `to_location`, `regrid`, `polygonize`, `contour`, `to_geodataframe`, `to_dataset` and `rasterize_like` took a
  declared no-data value such as `-9999` for a measurement. They now leave it out: `NaN` in an array or a table, the
  grid's own no-data value in a raster.
- **`analysis.count_domain_cells("depth")`** no longer counts the faces where `depth` has no data, and refuses a
  variable that is not on the faces. Without a variable it still counts every face.
- **`selection.coarsen(..., skipna=False)`** reads the declared no-data value as the number it is, as `NetCDFBase` and
  the mesh `reduce` do. It used to turn it into `NaN`
  ([#1935](https://github.com/serapeum-org/pyramids-core/issues/1935)). The default, `skipna=True`, is unchanged,
  and `mesh advanced coarsen --no-skipna` follows.
- **`NetCDFBase.curvefit(bounds=...)`** takes a side with one entry, such as `([0.0], [10.0])`, for every parameter, and
  raises for a lower bound equal to its upper one or a `None` inside the pair (use `np.inf`). They used to pass the
  check and then answer `NaN` in every cell
  ([#1934](https://github.com/serapeum-org/pyramids-core/issues/1934)).
- **`spatial.crop(mask)` and `io.burn(geometry)`** on a mesh reproject features that declare another CRS. They used to
  compare the raw coordinates, so a mask in metres kept a whole mesh in degrees
  ([#1948](https://github.com/serapeum-org/pyramids-core/issues/1948)).
- **`spatial.crop(bbox=...)`** on a mesh keeps the faces along a box edge that curves in the mesh CRS, takes
  `west > east` in degrees for a box across the 180 line, and raises for four numbers that are not a box. It used to
  answer an empty mesh for the last two. An infinite side raises for a box in another CRS, except the south or north of
  one in degrees. `selection.subset(bbox=...)` follows the same rules
  ([#1944](https://github.com/serapeum-org/pyramids-core/issues/1944),
  [#1959](https://github.com/serapeum-org/pyramids-core/issues/1959)).
- **`analysis.focal_std`** on a mesh is right for values far larger than their spread, where it answered 0 or many times
  too much ([#1945](https://github.com/serapeum-org/pyramids-core/issues/1945)).
- **`analysis.footprint`** returns a `GeoDataFrame` with the mesh CRS, one row per separate outline, or `None` when
  nothing is covered.
- **`selection.groupby_bins`** with explicit edges leaves out a step on the first edge, and raises for a step outside
  every bin, where it used to include the one and silently drop the other. With a number of bins, `right=False` has no
  effect any more: those bins always include their right edge, as on `NetCDFBase`. The `mesh advanced groupby-bins`
  command still includes the first edge by default, and follows the other two changes.

```python
# before
area = mesh.analysis.footprint("depth").area
binned = mesh.selection.groupby_bins([0, 6, 12])

# after
area = mesh.analysis.footprint("depth").union_all().area
binned = mesh.selection.groupby_bins([0, 6, 12], include_lowest=True)
```

These still work with a `DeprecationWarning`, and are removed in 0.100.0:

| old | new |
|---|---|
| `analysis.extract(x, y, "depth")` | `analysis.sample("depth", x, y)` |
| `analysis.isin(test_values=...)` | `analysis.isin(test_elements=...)` |
| `analysis.get_histogram(value_range=(a, b))` | `analysis.get_histogram(min_value=a, max_value=b)` |
| `vector.cluster(lower=a, upper=b)` | `vector.cluster(lower_bound=a, upper_bound=b)` |
| `vector.contour(levels=...)` | `vector.contour(fixed_levels=...)` |
| `spatial.resample("1MS")` | `selection.resample("1MS")` |

`sample` is not `extract(x, y)` under another name. It reads one step of a temporal variable, the first unless you pass
`time_index=`, needs `method="nearest"` for a variable on the nodes, and answers `NaN` in a gap, where `extract` handed
back the stored no-data value. `extract_series` reads every step at a table of points, for a variable on the faces; on
the nodes, call `sample` once per step. `extract()` without points now answers every value the variable holds, as it
does on `Dataset`.

**`MeshDataset.bounds` returns a `GeoDataFrame`, and `time_values` is renamed `time_stamp`.** Both align the mesh
with the raster classes it is deliberately kept parallel to
([#1855](https://github.com/serapeum-org/pyramids-core/issues/1855)).

`bounds` used to answer a bare `(xmin, ymin, xmax, ymax)` tuple. It now answers a one-row `GeoDataFrame` whose
geometry is the bounding polygon, exactly as `Dataset.bounds` does, and the four numbers move to the new
`total_bounds` — the name geopandas gives that array, and the member
`pyramids.base.protocols.SpatialObject` requires:

```python
# before
xmin, ymin, xmax, ymax = mesh.bounds

# after
xmin, ymin, xmax, ymax = mesh.total_bounds     # NumPy array, the same four numbers
mesh.bounds                                    # GeoDataFrame, one polygon, CRS set
```

`Mesh2d.bounds` — the topology object reached as `mesh.mesh` — is **unchanged** and still returns the tuple. Only
the dataset-level property moved.

`MeshDataset.time_values` is deprecated in favour of `time_stamp`, which is what `NetCDFBase` already calls the
parsed coordinate. The old name still works and returns the same value, with a `DeprecationWarning`:

```python
# before
stamps = mesh.time_values

# after
stamps = mesh.time_stamp
```

The rename exists because `NetCDFBase.get_time_values` uses that word for the **raw, undecoded** offsets, so
`time_values` meant parsed on one class and raw on the other. Note that the two classes' `time_stamp` do not
return the same element type: `NetCDFBase.time_stamp` gives formatted date strings, while `MeshDataset.time_stamp`
gives `numpy.datetime64` / `cftime` objects, or plain numbers for a time axis that names no dates. Code written
generically over both should normalise before comparing.

**A mesh built from arrays names its dimensions.** `MeshDataset.from_arrays`, `from_mesh1d` and
`variables.with_variable` used to leave `MeshVariable.dimensions` empty. They now set the names the file writer
uses ([#1856](https://github.com/serapeum-org/pyramids-core/issues/1856)):

```python
mesh = MeshDataset.from_arrays(..., data={"depth": np.zeros((3, n_face))})
mesh["depth"].dimensions          # before: ()     after: ("time", "mesh2d_nFaces")
```

The first axis of the array you pass is still read as time. What changes is what depended on the names being
empty:

- **A 3-D array keeps its middle axis when time is collapsed.** After `selection.isel(time=0)`, or a `reduce`, the
  remaining axis used to be taken for time. It now reads as layers: `has_time` is `False`, `n_layer` gives its
  length, and a second `reduce` raises `ValueError` instead of averaging over the layers.
- `polyfit`, `curvefit`, `harmonic` and `mann_kendall` name the element axis `mesh2d_nFaces` instead of `face`, as
  they already did for a mesh read from a file.
- `selection.rename_dims` and `selection.drop_dims` find the dimensions. `drop_dims("time")` used to raise.
- `interop.to_xarray` calls the middle axis of a 3-D array `depth_dim1` instead of `depth_axis1`, matching the
  written file.

If a 2-D array holds layers rather than time steps, set `mesh["depth"].dimensions` yourself, as before.

**A mesh variable read from a file is laid out as `(time, ..., element)`.** D-Flow FM stores a layered result as
`(time, face, layer)`, and the values used to come back like that. The rest of the package expects
`(time, layer, face)`, so `selection.isel_layer(0)` gave the values of one face, `selection.isel(element=...)` gave
wrong values, `spatial.crop`, `analysis.to_location` and `analysis.fill_na_spatial` failed, and `io.to_file` wrote a
`(time, face, face)` variable, filled up with `9.97e+36`, without an error
([#2146](https://github.com/serapeum-org/pyramids-core/issues/2146)). `read_file`, `open_mfdataset` and `from_xarray`
now lay every variable out the same way, whatever the file does. This changes the shape of a variable that the file
stores in another order:

```python
salinity = MeshDataset.read_file("cb_3d_map.nc")["mesh2d_sa1"]
# before: (73, 550, 10)     after: (73, 10, 550)
salinity.data[:, 0, :]      # layer 0, was salinity.data[:, :, 0]
```

`selection.isel_layer(0)` now gives layer 0 in either case. A file that `io.to_file` wrote from such a variable is
wrong: write it again from the original.

- **A wet/dry mask is always `(time, element)`**, as the documentation of `MeshVariable.active` says. Selecting time
  steps of a variable that was built with time last gives a mask in that layout as well.
- **`io.to_file` refuses a variable whose sizes do not fit its dimension names**, such as a `(face, time)` array passed
  to `from_arrays`, which reads the first axis as time. It used to fill the variable up with `9.97e+36` when it had too
  few values, and to stop with an error of GDAL when it had too many. Turn the array, or set
  `mesh["depth"].dimensions = ("mesh2d_nFaces", "time")`.
- **`io.to_dataset`, `io.rasterize_like` and `glyph.to_image` ask for one layer**, also when a variable has only one.
  `io.rasterize_like` used to take the first layer of a `(layer, face)` variable without saying so, and `io.to_dataset`
  rasterised a `(time, face, 1)` variable with `method="linear"`, though not with `"nearest"`. Use
  `mesh.selection.isel_layer(0)` first.

**A fit of a layered mesh keeps its layers.** After `polyfit`, `curvefit`, `harmonic` or `mann_kendall` on a
`(time, layer, face)` variable, `n_layer` used to give the number of coefficients and `isel_layer(k)` used to pick a
coefficient. Both now mean the layers. To reach one coefficient, pick the layer first and call `isel_layer` again;
on a mesh without layers one call still does it.

**Plain numbers on a dated time axis drop the dates.** `selection.assign_coords(time=[0, 6, 12])` and a `reduce`
grouped by numbers or names used to keep the file's time units, so `to_file` stored the numbers as dates near 1970.
The units now go, and the file stores the numbers as they are. Dates, including month labels such as `"2020-01"`, are
stored as before.

**A mesh keeps a time axis that names no dates.** A file whose `time` has no `units`, or has units such as `hours`
that name no start date, used to answer the step positions `[0, 1, 2]`, and saving the mesh dropped the axis
([#1888](https://github.com/serapeum-org/pyramids-core/issues/1888)). Its numbers are now the time stamps, on read and
on save:

- `time_stamp` gives `[0.0, 6.0, 12.0]`, and `selection.sel(time=6)` finds the second step. To pick a step by its
  position, use `selection.isel(time=1)`.
- `selection.differentiate`, `integrate` and the fits work per stored unit instead of per step.
- A unit such as `hours` is not kept, so the saved file holds the numbers without it.

**Dates stay dates on a mesh's time axis.** After `selection.assign_coords` with dates, `selection.pad` or
`selection.groupby_bins`, `time_stamp` used to give nanoseconds since 1970, such as `1.5778368e+18`. It now gives
`datetime64` values, as for a mesh read from a file. `assign_coords` also takes pandas and `cftime` dates.

**A packed mesh file reads in physical units.** A variable stored with `scale_factor` / `add_offset` used to read as the
stored counts ([#1887](https://github.com/serapeum-org/pyramids-core/issues/1887)). It now reads as `float64`, with
`NaN` for the gaps. If you applied the scale and offset yourself, remove that step. `valid_min`, `valid_max` and
`valid_range` describe the stored counts, so a packed variable no longer carries them.

**`analysis.identical` on a mesh ignores the `history` attribute.** The operations `NetCDFBase` records, such as
`reduce`, `rolling` and `to_crs`, now add a timestamped line to it on a mesh too, so the same steps run twice would
otherwise compare as different. Not every operation is recorded: `analysis.combine`, `differentiate` and `integrate` are
not.

**`NetCDF` and `Container` are renamed (hard break, batched for 0.90.0).** The abstract base class `NetCDF` is
renamed to **`NetCDFBase`**, and the concrete whole-file container `Container` is renamed to **`NetCDF`**.
`Variable` keeps its name. The entry points (`read_file` / `from_bytes` / `from_array` / `create` / ...) return
the type that is now simply called `NetCDF`, so the type you hold matches the name you called.

This is the one place in this guide where `isinstance(x, NetCDF)` does **not** keep working unchanged — `NetCDF`
now names the container only:

| check | before | after |
|---|---|---|
| `isinstance(container, NetCDF)` | `True` | `True` |
| `isinstance(variable, NetCDF)` | `True` | **`False`** — a variable is not the container type |
| `isinstance(x, NetCDFBase)` | (base was named `NetCDF`) | `True` for both — the "any netcdf object" check |

Migration:

- Replace any `isinstance(x, NetCDF)` that meant "any netcdf object" with `isinstance(x, NetCDFBase)`.
- `Container` keeps working as a `DeprecationWarning`-emitting alias of `NetCDF` (`Container is NetCDF`); switch
  imports from `Container` to `NetCDF`.
- Code that already wrote `NetCDF.read_file(...)` and expected a container is unaffected — the result now *is* a
  `NetCDF`.

```python
# before
from pyramids.netcdf import Container
nc = NetCDF.read_file("cube.nc")           # a Container
is_nc = isinstance(nc.get_variable("t"), NetCDF)   # True

# after
from pyramids.netcdf import NetCDF, NetCDFBase
nc = NetCDF.read_file("cube.nc")           # a NetCDF
is_nc = isinstance(nc.get_variable("t"), NetCDFBase)   # True (isinstance(..., NetCDF) is now False)
```

**`NetCDF.get_all_metadata` is now `NetCDF.refresh_metadata`.** "all" implied it returned *more* metadata than
the cached `metadata` property; the only difference is that it is an uncached re-read. The new name says so, and
it now also **stores the fresh result as the cached value** (so a later `.metadata` read returns it), matching
the `refresh_from_db` / `Session.refresh` idiom. `get_all_metadata` keeps working as a `DeprecationWarning`-emitting
alias — note it is **not** byte-for-byte behaviour-preserving: it inherits the new cache write, so after calling it
`nc.metadata` returns the freshly re-read value rather than any previously cached one.

```python
# Before
md = nc.get_all_metadata()
# After
md = nc.refresh_metadata()   # same metadata, and nc.metadata now returns it too
```

**Mesh naming cleanup (`netcdf/ugrid/`).** Several `MeshDataset` / `MeshVariable` / `MeshSpatialIndex` members,
and one `mesh.analysis` method, were renamed for consistency with the `n_*` family, the `sel`/`isel` rule, and
the xarray idiom. Each old name keeps working as a `DeprecationWarning`-emitting alias (behaviour identical)
**except** the two GDAL-fed constructors, which were internal plumbing and are now private with **no** alias.

| old | new | note |
|---|---|---|
| `MeshDataset.data_variable_names` | `MeshDataset.variable_names` | parity with the sibling `NetCDF.variable_names` |
| `MeshVariable.time_index` | `MeshVariable.time_axis_index` | returns the time *axis number*, not a time *step* |
| `MeshDataset.n_layers` | `MeshDataset.n_layer` | singular, matching `n_node`/`n_face`/`n_edge` |
| `MeshDataset.n_layer_interfaces` | `MeshDataset.n_layer_interface` | singular `n_*` family |
| `MeshDataset.get_data(name)` | `mesh[name]` (or `mesh.get(name, default)`) | `get_data` duplicated subscription |
| `MeshSpatialIndex.face_tree` | `MeshSpatialIndex.face_centroid_tree` | it is a KD-tree on face centroids |
| `MeshSpatialIndex.face_strtree` | `MeshSpatialIndex.face_rtree` | drops shapely's `STRtree` type name |
| `Mesh2d.from_gdal_group` | `Mesh2d._from_gdal_group` | **private, no alias** — internal GDAL path |
| `Connectivity.from_gdal_array` | `Connectivity._from_gdal_array` | **private, no alias** — internal GDAL path |
| `MeshDataset.data_vars` | `MeshDataset.variables` (or `mesh[name]`) | `variables` gained a read half |
| `mesh.analysis.clip_values(lower, upper)` | `mesh.analysis.clip(min, max)` | `clip` clamps, `crop` subsets |


**`clip` clamps values on every class now (issue #1687).** The verb used to mean opposite things: it clamped
values on `Dataset` and `NetCDF` but subset geometry on the mesh, so the mesh clamp was spelled `clip_values` to
avoid the collision. The spatial `mesh.analysis.clip` / `MeshDataset.clip` were deprecated by #1723 and removed
at 0.90.0, which freed the name, so there is now one rule across the stack: **`clip` clamps, `crop` subsets**.

- **`mesh.analysis.clip_values(lower, upper)` -> `mesh.analysis.clip(min, max)`**, matching the raster
  spelling. `clip_values` keeps working as a `DeprecationWarning`-emitting alias **until 0.100.0** and
  still accepts `lower=`/`upper=` by keyword, so a caller using either form is not broken.
- **A pre-0.90.0 spatial call is refused, not reinterpreted.** `mesh.analysis.clip(polygon)` would now land on
  `min`, so it raises `TypeError: clip() needs a number for a bound; got <POLYGON ((2 0, 2 2, 0 2, 0 0,
  2 0))>.` rather than clamping against a geometry. Reach the polygon path through
  `mesh.spatial.crop(mask)`.
- **The rule covers the raster and mesh classes, not vector.** `FeatureCollection.clip(mask)` is
  `geopandas`' `GeoDataFrame.clip` and still cuts geometry, as does `pyramids vector clip`. That
  split follows the ecosystem — `geopandas` and `rasterio` spend `clip` on geometry, `numpy` and
  `xarray` on clamping — and is tracked in #1852 rather than changed here.
- **The CLI follows the same rule (issue #1848).** `pyramids mesh select clip` clamps now; it named a
  polygon crop until 0.90.0, and that path is `crop --mask`. A surviving `clip --mask poly.geojson`
  is refused by argparse rather than clamping against a file path. `clip-values` and
  `subset-by-bounds` remain as deprecated aliases until 0.100.0, each printing a notice to stderr;
  `subset-by-bounds` was already a duplicate of `crop --bbox`. The `--lower`/`--upper` flag names are
  unchanged, so only the verb moved, and the bound-validation message still reports `min`/`max`
  rather than the flags, as it did before this change.


**`mesh.variables` became a mapping (`netcdf/ugrid/`).** `MeshDataset.variables` used to be an edit-only
engine, so `mesh.variables[name]` raised `TypeError`. It is now a read-only `Mapping` as well — subscript,
`in`, `len`, `iter`, `reversed`, `get`, `keys`/`values`/`items` — matching `NetCDFBase.variables`, and the
editing verbs are unchanged. `MeshDataset.data_vars` is deprecated in its favour and removed at 0.90.0.

Three behaviours of the accessor object itself changed as a result. None is reachable from the mapping reads
above; they matter only if you compared, hashed or truth-tested the accessor:

| expression | before | now |
|---|---|---|
| `bool(mesh.variables)` | always `True` | `False` when the mesh has no data variables |
| `hash(mesh.variables)` | worked | `TypeError` — a handle, not a value; the twin is unhashable too |
| `mesh.variables == other` | accessor identity | same names mapped to the same variable objects |

If you need the old truthiness, test `mesh.variables is not None`. Note `MeshDataset` itself has been a read
mapping over the same objects all along (`mesh[name]`, `mesh.get`, `len(mesh)`, `name in mesh`), so that remains
the shortest spelling for a single lookup.

```python
# Before
var = mesh.get_data("salinity")
axis = var.time_index
n = mesh.n_layers
names = mesh.data_variable_names
# After
var = mesh["salinity"]          # or mesh.get("salinity") for a default
axis = var.time_axis_index
n = mesh.n_layer
names = mesh.variable_names
```


**`mesh.coarsen` refuses a ragged axis (`netcdf/ugrid/`, BREAKING).** `MeshDataset.coarsen`'s new `boundary`
parameter defaults to `"exact"`, matching `NetCDFBase.coarsen`. The mesh previously dropped a trailing partial
window silently and documented that it did, so a call whose window does not divide the axis evenly now raises
instead of returning a shorter series:

```python
# before — 3 steps, window 2
mesh.selection.coarsen(window=2)            # -> 1 block, the 3rd step dropped
# after
mesh.selection.coarsen(window=2)            # -> ValueError: ... 1 step(s) would be left over
mesh.selection.coarsen(window=2, boundary="trim")   # the old behaviour, explicitly
mesh.selection.coarsen(window=2, boundary="pad")    # keep the tail as a shorter block
```

The same applies to the CLI: `pyramids mesh coarsen --window N` now exits with an error on a ragged axis; pass
`--boundary trim` for the previous behaviour. `coarsen` also gained `skipna` and `q`, and still refuses the
counting reducers (`count`/`all`/`any`) — use `reduce(how=...)` for those, which declares their flag no-data.

**Mesh members that gained an option (`netcdf/ugrid/`, additive).** Each is keyword-only with its twin's default,
so existing calls are unaffected:

| member | new option |
|---|---|
| `diff` | `label` |
| `shift` | `fill_value` |
| `interp_like` | `method` |
| `cumsum`, `cumprod`, `argmax`, `argmin`, `idxmax`, `idxmin` | `skipna` |
| `sortby` | `ascending` |
| `drop_duplicates` | `keep` |

**`mesh.to_crs(to_epsg=)` is deprecated (`netcdf/ugrid/`).** `crs` is now the primary parameter, matching
`NetCDFBase.to_crs`; `to_epsg` keeps working with a `DeprecationWarning` and is removed at 0.90.0. Passing both
raises.
**`NetCDF.meta_data` is now `NetCDF.metadata`** (part of the dataset naming cleanup, issue #1462). `meta_data`
keeps working as a `DeprecationWarning`-emitting alias and still returns the same cached `NetCDFMetadata`. See the
[dataset](#dataset) section's rename table for the full list.

**The unstructured-mesh data model was renamed from `Ugrid*` / `Network1d` to `Mesh*`.** The classes were
named after the UGRID NetCDF convention and one hydrodynamic use case; they are general GIS mesh types, so the
names now match the rest of the package (the plugin entry point is already `pyramids.mesh_drivers`, and the 2D
topology was already `Mesh2d`). The old names still import and resolve to the new ones, emitting a
`DeprecationWarning`; they are scheduled for removal in a future release.

| old | new |
|---|---|
| `UgridDataset` | `MeshDataset` |
| `Network1d` | `Mesh1d` |
| `UgridMetadata` | `MeshMetadata` |
| module `pyramids.netcdf.ugrid.network` | `pyramids.netcdf.ugrid.mesh1d` |

- The import path `pyramids.netcdf.ugrid` is unchanged, and `from pyramids.netcdf import MeshDataset` (the
  top-level re-export) works as before under the new name.
- `MeshDataset` and `Mesh2d` / `Mesh1d` are unchanged in behaviour -- only the names differ. `MeshDataset` holds
  a `Mesh2d` topology plus data variables; `Mesh1d` is the 1D topology (nodes + edges), the peer of `Mesh2d`.
- To find every affected call site, run your suite with `python -W error::DeprecationWarning -m pytest` (see the
  command at the top of this guide).

**A container now duck-types as a sequence, because it gained `__iter__` and `__len__`.** `NetCDF` had
neither dunder before, so every `isinstance(x, Iterable)` test answered `False` for one. That flipped:

| expression | before | now |
|---|---|---|
| `isinstance(nc, collections.abc.Iterable / Sized / Container)` | `False` | `True` |
| `isinstance(nc, collections.abc.Mapping / Sequence)` | `False` | `False`, unchanged |

- The case to check is a helper of your own that accepts "anything iterable". It used to reject a container
  outright and now quietly receives a list of name strings, so a mistake fails later and less clearly than it
  used to. Gate on `isinstance(x, NetCDF)` first if that matters.
- **Array coercion now raises, where a container used to answer uselessly.** `np.asarray(nc)` returned a 0-d
  object array wrapping the container; it now raises `TypeError` pointing at `nc["name"].read_array()`. That is
  a hard change, but the old value was a box around the object rather than any of its data, so nothing could
  have been computing with it.

  The refusal exists for the *variable* case, where leaving the coercion alone would have been worse than
  useless: iterating a variable yields nothing, so `np.mean(nc["t2m"])` would have answered `nan` for a cube of
  real values. `origin/main` raised there, and so does this — only the exception type differs.
- `np.array([nc], dtype=object)` still boxes the dataset and is still `(1,)`: that request reads nothing and
  fabricates nothing, so it is the one `__array__` honours.
- `bool(nc)` is unaffected: `Dataset.__bool__` still refuses, and takes precedence over `__len__`. Ask
  `len(nc) == 0` whether a container is empty.

**`to_xarray()` decodes the CF time axis, so the coordinate is `datetime64[ns]` rather than `float64`.**
Hard change, silent for the read side — nothing raises and nothing warns when the axis decodes. The bridge
exists to hand you to xarray, and `resample`, `.dt` and `groupby("time.<component>")` all raised on the numeric
index it used to produce.

```python
xds = nc.to_xarray()
xds.coords["time"].values[:2]   # was [0., 6.]  ->  now ['2024-01-01T00:00', '2024-01-01T06:00']
xds.coords["time"].attrs["units"]      # was 'hours since 2024-01-01'  ->  now KeyError
xds.coords["time"].encoding["units"]   # 'hours since 2024-01-01'
```

- **`units` and `calendar` move from `attrs` to `encoding`.** The values are no longer expressed in them, so
  carrying them as attributes would describe the coordinate wrongly and invite a double decode on write. That
  is where xarray itself keeps them. Code reading `xds.time.attrs["units"]` must read `.encoding["units"]`.
- **`to_xarray(decode_times=False)` restores the old output exactly** — the stored offsets, with `units` and
  `calendar` still in `attrs`. It is the spelling that now matches `get_dimension_values("time")`.
- **A CF bounds array follows the coordinate that names it.** CF says a bounds variable declares no units of its
  own and inherits the parent's, so a decoded `time` no longer sits beside a numeric `time_bnds`.
- **Only a standard calendar inside `datetime64[ns]` decodes.** A `360_day` or `noleap` axis would decode to
  `cftime` objects, which GDAL has no band type for, and an instant outside the type's range would wrap rather
  than raise. Those axes keep their offsets — and now say so, with a new `TimeDecodingWarning` naming the
  dimension and the reason. Five of the repo's own fixtures take that path, so a project running
  `-W error::UserWarning` will see it. Silence it with
  `warnings.filterwarnings("ignore", category=TimeDecodingWarning)` from `pyramids.errors`.

**`from_xarray()` writes the time axis in the CF units the array's `encoding` names, not `seconds since
1970-01-01`.** Hard change, silent — the instants are the same, the file is byte-for-byte different. A
`datetime64` coordinate carrying `units` (and optionally `calendar`) in its `encoding` is encoded back into
them, so a `to_xarray()` → `from_xarray()` round trip returns the axis it started with instead of rebasing it on
the epoch and stamping a `proleptic_gregorian` calendar the source never declared. An array with no such
encoding still takes the epoch, unchanged.

**`get_variable` returns a `LabeledArray`, not a raw `gdal.MDArray`, for a variable with no raster plane.**
Two shapes are affected: a 1-D array (a profile axis, a bounds array, a hybrid-sigma coefficient), and a string or
compound array. GDAL cannot expose either as a raster, and `get_variable` used to hand the `MDArray` straight back.

```python
bounds = nc.get_variable("time_bounds")   # was gdal.MDArray, now LabeledArray
bounds.values                             # np.ndarray  (was: bounds.ReadAsArray())
bounds.dims                               # ('number_of_time_bounds',)
bounds.shape                              # (2,)
```

- **Replace the GDAL calls with attributes.** `ReadAsArray()` → `.values`, `GetDimensions()` → `.dims` / `.shape`,
  `GetDataType()` → `.values.dtype`. For a **string** variable `Read()` was the reader (`ReadAsArray` cannot serve
  one), and its replacement is `.values` — or `.values.tolist()` for the plain list `Read()` returned.
- **The labels come with it.** `GetUnit()` → `.unit`, `GetNoDataValueAsDouble()` → `.no_data_value`,
  `GetScale()` / `GetOffset()` → `.scale` / `.offset`, and the attribute API → `.attributes`. Without these a
  `-9999.0` in `values` would be indistinguishable from real data, and a packed variable's unit would label the
  wrong numbers. `.name` is the name you asked for, group path included.
- **Values are as stored.** No CF time decoding, and no `scale_factor` / `add_offset` applied — matching
  `read_array`'s own `unpack=False` default. Unpack with `.values * .scale + .offset`, or ask
  `read_array(name, unpack=True)`.
- **A string variable is `object`**, holding `str` and `None` for a missing entry. A `<U` array cannot represent a
  missing entry, so letting NumPy choose made the dtype depend on whether every record happened to be written.
- **A compound variable decodes to a structured `ndarray`** — index fields with `values["code"]`; it is not an
  `np.recarray`, so `values.code` does not work. GDAL's netCDF driver reduces a fixed-length character-array member
  of a compound to its first byte (`u1`); that is a driver limitation this does not correct.
- **Windowed and strided reads are gone.** The `MDArray` allowed `Read(array_start_idx=..., count=...)` and
  `GetView`; the wrapper is materialised whole, so slice `.values`. There is no windowed route for these variables
  now: `read_array(variable=...)` also reads the whole array, and refuses `window`, `bbox` and `chunks` for them.
- **`nc.variables[name].values` is read-only** for these variables. The mapping caches one object per name and
  hands it to every caller, so a write would have been visible through `variables` but not `get_variable` or
  `read_array`. Take `.copy()` to modify it; `get_variable` returns a fresh, writeable wrapper each call.
- **Two things now raise that did not.** A compound record with a string field cannot be read through GDAL's Python
  bindings by any means, so `get_variable` refuses it by name with a `ValueError`, where it used to return an
  unreadable handle. And the raster-only operations — `crop_variable`, `reproject_variable`, `resample_variable`,
  `plot(variable=)`, `open_mfdataset(variable=)` — refuse a non-raster variable with a `ValueError` naming it,
  where they used to fail with `AttributeError: 'MDArray' object has no attribute ...`.
- `LabeledArray` is the class `LabeledDataset["var"]` already returned, exported from `pyramids.netcdf`. The two
  agree on type but not always on values: `LabeledDataset` decodes a CF time axis and applies its store's current
  selection. The private `_read_md_array` still returns the `MDArray`; only the public accessor wraps.

**A time axis outside `datetime64[ns]`'s range now decodes to `cftime` objects instead of wrapping.**
Soft change, warned — a `UserWarning` names the axis and its units. Only arrays that were previously **wrong** change:
`decode_cf_time` cast to `datetime64[ns]` under a guard that cannot fire, because a date beyond the type's
1677-09-21 to 2262-04-11 range does not raise on the cast, it wraps.

```python
import numpy as np
from pyramids.netcdf.utils import decode_cf_time

decode_cf_time(np.array([400_000]), "days since 1970-01-01", "standard")
# before -> np.datetime64('1896-01-21T00:50:52.580896768')   # the date is year 3065
# after  -> cftime.real_datetime(3065, 3, 1)                 # + UserWarning
```

**A missing timestep is now `NaT` rather than the epoch.** `cftime` marks the offsets it cannot decode — a
`NaN` or an `inf` — and that mark used to be dropped, leaving the fill value, which is the origin, so a missing
timestep read back as a real date. It is now `NaT` in a `datetime64` result and `None` in an object one. Values
change wherever an axis has missing offsets, and they change from wrong to right; the integer decode path has
always behaved this way, so only the `cftime` path moves.

**A `"months since …"` axis on a non-`360_day` calendar now raises a clearer error.** It always raised — a
calendar month has no fixed length, so `cftime` allows the unit only on `360_day` — but the `ValueError` came
from inside `cftime`, naming neither the axis nor the store. It now names the axis, units and calendar and
chains the original. Nothing that previously succeeded now fails.

Both bounds are affected, and no large offset is needed to reach one: a store written against a
`days since 0001-01-01` epoch is out of range at offset **zero**. Its in-range dates are unaffected — a
20th-century date on that epoch still decodes to `datetime64[ns]` exactly as before.

**Which object you get back is `cftime`'s choice, and it decides what still works downstream.** It follows the
**origin**, not the dates: when proleptic Gregorian rules already cover the origin — a `proleptic_gregorian`
calendar, or a mixed-calendar origin after the 1582 reform — you get `cftime.real_datetime`, a `datetime`
subclass, so `pandas` gives `datetime64[us]` and `to_dataframe` / `to_parquet` / `to_csv` all keep working and
now carry the *correct* date. That covers the common far-future case above. A pre-1582 origin on a mixed
calendar yields a true `cftime` datetime instead, for every value on the axis — including its post-1582 ones.

**`LabeledDataset.to_parquet` raises on that second case**, where it previously wrote a file full of wrapped
dates. Parquet has no type for a `cftime` datetime, so the write now fails with a `FailedToSaveError` naming the
offending columns rather than an `ArrowInvalid` from inside pyarrow. This was already the behaviour for a
non-standard calendar (`360_day`, `noleap`), which has always produced `cftime` objects — the change is that the
error explains itself. Use `to_csv`, which writes these stores unchanged, or select an in-range window first.

If you need `datetime64` regardless, the values were never trustworthy in this range; convert deliberately from
the returned objects, or read the axis with a calendar-aware library. Everything inside the range is unchanged.

**`str(nc)` is a different shape, and the summary now depends on whether you hold a container or a variable.**
Hard change, silent — nothing raises and nothing warns. Anything scraping the old text (log parsing, notebook
snapshots, doctests) will stop matching.

`__str__` was defined once on `NetCDF` and inherited by `Container` and `Variable` alike, so a container printed
raster fields it has no raster for: for a 12x5x5 cube at 0.25 degrees it reported `Dimension: 512 * 512` at
`Cell size: 1.0` — GDAL's in-memory placeholder for a multidimensional store. The summary is now chosen by type.

Before, both types printed the same block — `Cell size`, `Dimension`, `EPSG`, `projection`,
`Variables`, `Metadata`, `File` — every line indented by 12 spaces.

After, a container describes the store — this is the real output for
`tests/data/netcdf/cf__5v__1d4-3d1__geog__y-desc.nc`:

```
<Container cf__5v__1d4-3d1__geog__y-desc.nc>
  dimensions : valid_time=12, latitude=5, longitude=5
  variables  :
    expver      (12)  unknown
    latitude    (5)  float64  degrees_north
    longitude   (5)  float64  degrees_east
    t2m         (12, 5, 5)  float32  K
    valid_time  (12)  int64  seconds since 1970-01-01
  groups     : none
  CRS        : EPSG:4326
  attributes : 6 global
```

The listing is every array in the store, so the coordinate and auxiliary variables appear alongside the data
variables — a wider set than `variable_names` returns. On a grouped store each row is labelled by its full
`group/name` path, the way `variable_names` spells its names. At most ten rows are shown, followed by a
`... N more` line; the `dimensions` and `groups` lines truncate the same way once they get long.

and a variable describes the raster it is:

```
<Variable t2m - cf__5v__1d4-3d1__geog__y-desc.nc>
  grid    : 5 x 5 @ 0.25, EPSG:4326
  bands   : 12 along valid_time
  units   : K
  dtype   : float32
  no-data : nan
```

Three fields are gone from the text on purpose:

- the raw **projection WKT**, which ran to thousands of characters on one line — the CRS now prints as
  `EPSG:4326`, or the CRS name when there is no authority code;
- the whole **`meta_data`** object, replaced by a count of global attributes;
- the leading **12 spaces** on every line, which came from the f-string being indented inside the method.

**`repr()` is unchanged, and still shows the placeholder.** Only `str()` / `print(nc)` route to the new summary.
`repr()` remains `gdal.Info` on the underlying raster, so a bare `nc` in a notebook cell, a debugger's variable
pane and pytest's assertion output all still report `Size is 512, 512` for a container. Use `print(nc)` where you
want the summary.

If you were parsing `str()`, read the properties instead: `nc.cell_size`, `nc.rows`, `nc.columns`, `nc.epsg`,
`nc.crs`, `nc.variable_names`, `nc.meta_data`.

**`NetCDF.variable_names` answers a different question, so the set of names changes.** Hard change, silent —
nothing raises and nothing warns, and both the membership and the order can move. The property used to hand
back the CF classification's own list; it now filters the store's declared list, which means it walks sub-groups
and it drops the arrays CF says are not data. `nc.variables` has the same keys, so it moves with it.

Two things change, and they pull in opposite directions:

- **Group-qualified names appear.** A grouped netCDF-4 store's sub-group arrays are enumerated now, named by
  their path with `/` as the separator. On the repository's own `none__35v__1d35__groups-nc4.nc` fixture the
  list goes from **1 name to 29**, 28 of which carry a `/`:

  ```python
  # Before
  nc.variable_names     # ['UTC_time']

  # After
  nc.variable_names     # ['UTC_time',
                        #  'mozaic_flight_2012030403540535_ascent/air_press',
                        #  'mozaic_flight_2012030403540535_ascent/CO', ...]   <- 29 in all
  ```

- **CF's non-data arrays leave.** A bounds array, a 2-D curvilinear coordinate field, an ancillary variable is
  still in the store and still readable, but it is no longer *enumerated* as a data variable. Measured over the
  26 netCDF fixtures in the repository: 18 lists are byte-identical, 8 changed, and **none changed order
  alone**. What left, by fixture: `lat_bnds` / `lon_bnds` / `time_bnds` (two fixtures), `lon_rho` / `lat_rho` /
  `Cs_r` / `h` (a curvilinear ROMS grid, 6 names → 2), `xc` / `yc`, `DQF` / `band_id` / `band_wavelength`,
  `expver`, and UGRID's `face_node_connectivity`.

Nothing became unreachable. Every name that left is still accepted by `get_variable`, and asking `variables`
for one says so rather than raising a bare `KeyError`:

```python
nc.variable_names                 # ['tos']            <- was ['lon_bnds', 'lat_bnds', 'time_bnds', 'tos']
nc.get_variable("lat_bnds")       # still works, shape (170, 2)
nc.variables["lat_bnds"]          # KeyError: "'lat_bnds' is not a data variable, so it is not a key of
                                  #  `variables`; read it with `get_variable('lat_bnds')`."
```

A group-qualified name works the same way, and a group can also be opened on its own:

```python
nc.get_variable("mozaic_flight_2012030403540535_ascent/CO")        # shape (74,)
nc.get_group("mozaic_flight_2012030403540535_ascent").variable_names
# ['air_press', 'CO', 'O3', 'altitude']
```

The order within the list is the store's declaration order rather than the classification's. That matters
beyond iteration: `_fan_out_eager` templates a container-wide result from the **first** spatial variable —
taking its geotransform, CRS, no-data and extra dimensions — so a container-wide `to_crs`, `resample` or `crop`
can template from a different variable than it did before, and the order propagates into `to_netcdf` and
`to_xarray` output.

What to do: if you iterated `variable_names` to convert, export or plot a whole store, re-measure what you get.
A grouped store now hands you every group's arrays under `/`-qualified names — filter on `"/" not in name` if
you want only the root's. A CF store hands you fewer names — name the bounds or ancillary arrays you need
explicitly and read them with `get_variable`. If you depended on the sorted order, sort explicitly:
`sorted(nc.variable_names)`.

**`NetCDF.to_xarray()` on a grouped store exports every group's arrays, under flattened names.** Hard change,
silent. It followed `variable_names`, so where that returned one name the export had one data variable. On the
same grouped fixture:

```python
# Before
list(nc.to_xarray().data_vars)    # ['UTC_time']

# After
list(nc.to_xarray().data_vars)    # ['UTC_time',
                                  #  'mozaic_flight_2012030403540535_ascent_air_press',
                                  #  'mozaic_flight_2012030403540535_ascent_CO', ...]   <- 9 in all
```

Three rules decide those keys, and they are worth knowing before you index the result:

- **The `/` becomes `_`.** An `xr.Dataset` is one flat namespace and netCDF forbids `/` in a variable name, so
  a path is flattened with the group kept as a prefix — `flight_a/CO` and `flight_b/CO` stay apart as
  `flight_a_CO` and `flight_b_CO`. Exporting the group path verbatim produced a Dataset that could not be
  written back at all.
- **The store's own name wins a collision.** Where a flattened sub-group name lands on a name the store really
  holds — a root array literally called `flight_a_CO`, or a dimension coordinate of that name — the root array
  keeps the plain key and the *sub-group* array takes `_2`, `_3`, …, whichever order the two happen to be
  enumerated in. A `UserWarning` lists each rename as `store name -> export name`; the name before the arrow is
  the one `get_variable` takes, and the renamed variable also carries it as a `pyramids_store_name` attribute,
  since the suffixed key alone cannot be turned back into it.
- **A variable whose dimensions clash is skipped, with a warning naming it.** An `xr.Dataset` has one size per
  dimension name, which a grouped store need not honour: the fixture above holds 29 arrays across eight flight
  groups that all declare a `recNum` of their own, so 9 are exported and the other 20 are named in a
  `UserWarning` telling you to read them with `get_variable()` instead.

If you keyed the exported Dataset, or round-tripped it through `to_netcdf`, re-derive the keys rather than
hard-coding them — and catch the warnings if you need to know what was renamed or skipped.

**A reprojected, resampled or cropped container reports its own grid, not the source's.** Hard change, silent.
`to_crs`, `resample` and `crop` fan out over a container and build a new one, and the result's `x` / `y` axis
arrays are what its georeference is read from — pyramids prefers a coordinate pair over the stored transform.
Two things about those axes were wrong, in two different arms, and both are fixed.

**The in-memory result's axes are `float64`.** They took the *data* variable's dtype, so reprojecting an
`int16` raster into EPSG:3857 wrote metre coordinates into an `int16` axis, where every one of them saturated.
`coards__4v__1d3-3d1__y-desc.nc` → `to_crs(3857)`:

```text
# Before                                          # After
x  dtype int16,  [-32768, -32768, -32768, …]      x  dtype float64, [-17788309.8, -17464393.7, …]
y  dtype int16,  [ 32767,  32767,  32767, …]      y  dtype float64, [ 13331117.2,  13007201.1, …]
geotransform (-32768.0, 0.0, 0, 32767.0, 0, -0.0) geotransform (-17950267.9, 323916.1, 0,
             <- a zero pixel size                              13493075.2, 0, -323916.1)
```

**The written file no longer carries the source's `lat` / `lon`.** `to_crs`, `resample` and `crop` with a
`path=` argument stream the result to disk, and that writer copied the source's spatial coordinate arrays into
the output beside the result's own `x` / `y`. Reopening such a file read the lon/lat pair in preference to the
stored transform and reported the *source's* degrees under the result's CRS. Reprojecting
`cf__7v__1d3-2d3-3d1__y-asc.nc` to EPSG:3857 and reading the file back:

```text
# Before                                          # After
epsg          3857                                epsg          3857
geotransform  (0.0, 2.0, 0, 90.0, 0, -1.0)        geotransform  (-20037477.8, 1054539.6, 0,
              <- degrees, under a metre CRS                      242528680.9, 0, -1054817.1)
arrays        […, 'lat', 'lat_bnds', 'lon',       arrays        […, 'lat_bnds', 'lon_bnds',
               'lon_bnds', 'x', 'y']                             'x', 'y']
```

A spatial axis describes the grid it was written for, and every operation that reaches here has changed that
grid, so the result derives its own `x` / `y` and no source axis is carried as `lat` / `lon`. Bounds arrays
**are** still carried, and describe the source's rows. They lie on an axis of their own, such as `lat_170`, which
has the labels of the source (see above).

If you read a written file's `lat` / `lon` arrays, read `x` / `y` instead, or take the coordinates from the
container's `geotransform`. If you consumed the carried `lat_bnds` / `lon_bnds`, note that they describe the
*source* grid and always did — they are unchanged, only the axis that they lie on has another name. And if
you compared a reprojected container's `geotransform` against a stored value, re-derive it: on a raster whose
data dtype could not hold the new coordinates, the old number was not merely imprecise but degenerate.

### 0.37.0

Introduces the `Container` / `Variable` type split plus a wave of API consolidation. Each change below shows
**what changed** and the **before → after** so you can update at a glance.

#### At a glance

`breaking*` = only breaks *exact-type* checks; `isinstance(x, NetCDF)` still holds.

| Change | Kind | What you do |
|--------|------|-------------|
| `read_file` / `get_variable` return `Container` / `Variable` | breaking* | use `isinstance(x, NetCDF)` |
| `subset()` returns a `NetCDF`, not a `Dataset` | breaking* | nothing unless you used `type(x) is Dataset` |
| `CFInfo` is frozen | breaking | `dataclasses.replace(cf, ...)` |
| `LabeledDataset.read_file(engine=...)` validates `engine` | breaking | pass a valid engine name |
| `NetCDF(gdal_dataset)` direct construction | deprecated | use `read_file` / `get_variable` |
| `get_variable_names()` | deprecated | `variable_names` property |
| `NetCDF.plot(colour=...)` | breaking | loose colour kwargs + `axes=CoordinateSpec(...)` |
| `MetaData` / `DimMetaData` | deprecated | `ClassicDimMetadata` / `ClassicDimensionInfo` |
| kerchunk `backend="kerchunk"` | deprecated | `backend="legacy"` |
| `_LabeledArray` / `_apply_unpack` | renamed | `LabeledArray` / `apply_unpack` |

#### Breaking changes (update required)

**1. Opening a store returns `Container`; extracting a variable returns `Variable`.**
`NetCDF` is now a base class with two concrete subclasses. Both still pass `isinstance(x, NetCDF)`, so only
*exact-type* checks break.

```python
# Before — everything was a NetCDF
nc  = NetCDF.read_file("cube.nc")     # NetCDF
var = nc.get_variable("t")            # NetCDF
type(nc) is NetCDF                    # True

# After
nc  = NetCDF.read_file("cube.nc")     # Container
var = nc.get_variable("t")            # Variable
isinstance(nc, NetCDF)                # True   <- use this
type(nc) is NetCDF                    # False  <- this no longer holds
```

**2. `subset()` returns a `NetCDF` (a `Variable`), not a plain `Dataset`.**

```python
# Before
ds = nc.subset("t", time=0)           # Dataset

# After
var = nc.subset("t", time=0)          # Variable (a NetCDF); read_array()/crop()/sel() all still work
```

**3. `CFInfo` is immutable (frozen).** In-place assignment now raises `dataclasses.FrozenInstanceError`.

```python
# Before
cf.<field> = new_value                # mutated in place

# After
import dataclasses
cf = dataclasses.replace(cf, <field>=new_value)
```

**4. `LabeledDataset.read_file(engine=...)` validates the engine.** An unrecognised value now raises
`ValueError` instead of being silently ignored.

```python
# Before
ds = LabeledDataset.read_file(store, engine="zar")    # typo silently ignored

# After — valid: "zarr", "netcdf", "netcdf4", "hdf5", "h5netcdf", or None
ds = LabeledDataset.read_file(store, engine="zarr")
```

#### Deprecations (old still works, warns — update when convenient)

**5. Constructing the base `NetCDF(...)` directly is deprecated.** Use the typed entry points.

```python
# Before
nc = NetCDF(gdal_dataset)

# After
nc  = NetCDF.read_file("cube.nc")     # -> Container
var = nc.get_variable("t")            # -> Variable
```

**6. `get_variable_names()` -> the `variable_names` property.**

```python
# Before
names = nc.get_variable_names()
# After
names = nc.variable_names
```

**7. `NetCDF.plot` mirrors `Dataset.plot` — `colour=` is gone; colour is loose kwargs and coordinates group
into `axes=CoordinateSpec(...)`.** The `colour=` parameter and both the `ColorOpts` dataclass and its British
alias `ColourOpts` have been removed from `pyramids.netcdf`. Pass the colour knobs (`cmap`, `vmin`, `vmax`,
`robust`, `center`, `extend`, `levels`, `norm`) as loose keyword arguments, and group the curvilinear-coordinate
parameters (`coords`, `x_dim`, `y_dim`) into the new frozen `CoordinateSpec` dataclass passed as `axes=`.

```python
# Before
from pyramids.netcdf import ColourOpts
nc.plot("t2m", colour=ColourOpts(cmap="viridis", robust=True), x_dim="rlon", y_dim="rlat")
# After
from pyramids.netcdf import CoordinateSpec
nc.plot("t2m", cmap="viridis", robust=True, axes=CoordinateSpec(x_dim="rlon", y_dim="rlat"))
```

For colour-bar styling and data-style presets, pass the cleopatra bags exactly as `Dataset.plot` does —
`colorbar=ColorBar(...)` (or `colorbar=False` to hide it) and `data_style=DataStyle(...)`.

**8. Classic dimension models renamed.**

```python
# Before
from pyramids.netcdf.dimensions import MetaData, DimMetaData
# After
from pyramids.netcdf.dimensions import ClassicDimMetadata, ClassicDimensionInfo
```

**9. kerchunk `backend="kerchunk"` -> `backend="legacy"`.**

```python
# Before
nc.to_kerchunk("refs.json", backend="kerchunk")
# After
nc.to_kerchunk("refs.json", backend="legacy")   # or omit backend= for the native default
```

#### Renames where the old name still works (no rush)

**10. Promoted internals (underscore aliases kept).**

```python
# Before
from pyramids.netcdf.labeled import _LabeledArray
from pyramids.netcdf._lazy import _apply_unpack
# After
from pyramids.netcdf import LabeledArray
from pyramids.base._packing import apply_unpack  # canonical home
```

The `pyramids.netcdf._lazy.apply_unpack` / `_apply_unpack` re-export still resolves but is **deprecated** — import
`apply_unpack` from `pyramids.base._packing`. The `_lazy` alias ships with the lazy layer and will leave core when that
layer is extracted (see the lazy-plugin extraction plan, issue #1455).

Also: the private modules `_kerchunk.py` -> `_kerchunk_facade.py` and `_kerchunk_native.py` -> `_kerchunk_builder.py`
were renamed. They are internal — use `NetCDF.to_kerchunk` / `NetCDF.combine_kerchunk` rather than importing them.

#### New, opt-in capabilities (not breaking)

- **Typed dispatch:** branch on `isinstance(x, Container)` vs `isinstance(x, Variable)` instead of inspecting
  `is_subset` / `band_count`. Import from `pyramids.netcdf` or `pyramids.netcdf.variable`.
- **Cloud read tuning:** `CloudConfig(vsicurl_tuning=True, curl_cache_size=...)` enables the fast single-file
  `/vsicurl/` read preset.

#### Naming note

The new public types are named `Container` and `Variable`. They read cleanly when namespace-qualified
(`pyramids.netcdf.Container`). If you `from pyramids.netcdf import Variable` in a module that also uses a
labeled-array library, the name collides conceptually with that library's own `Variable` type — prefer the
namespace-qualified form, or alias on import:

```python
from pyramids.netcdf import Variable as NcVariable
```

#### Migration checklist

1. Pin the new `pyramids` version in your dependencies.
2. Run your suite under `-W error::DeprecationWarning` and fix everything it flags (items 5-10 above).
3. Fix the hard-behavior-change items (1-4) — they do not warn: search for `type(x) is NetCDF`, `type()` /
   `Dataset` checks on `subset()` results, `CFInfo` mutation, and unrecognised `LabeledDataset` engines.
4. Done — `isinstance(x, NetCDF)` keeps working, so most code needs no change.
