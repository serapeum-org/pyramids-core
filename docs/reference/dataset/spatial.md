# Spatial Operations

Crop, align, reproject, resample, CRS handling, and coordinate conversion.

`ds.spatial.same_grid(other)` is the predicate behind them: it answers whether two rasters
occupy one pixel grid in one CRS, and so can be combined cell by cell without
resampling. `align` is what you call when the answer is no.

```mermaid
flowchart LR
    SP(("Spatial<br/>ds.spatial"))
    SP --> C["<b>clip / align</b><br/>crop · align"]
    SP --> P["<b>predicates</b><br/>same_grid"]
    SP --> R["<b>reproject / resample</b><br/>to_crs · resample"]
    SP --> M["<b>CRS & longitude</b><br/>set_crs · wrap_longitude"]
    SP --> G["<b>gap fill</b><br/>fill_gaps"]
```

## Crop with a polygon, raster, or bbox tuple

`Dataset.spatial.crop(mask)` accepts a `FeatureCollection` / `GeoDataFrame`
polygon mask or another `Dataset` as a raster mask. For the common
"clip to a geographic bounding box" case, pass the keyword-only
`bbox=(W, S, E, N)` (and `epsg=` if the bbox isn't in the dataset's
own CRS) — pyramids builds the one-row `FeatureCollection` for you and
routes through the same polygon path. The same `bbox=` / `epsg=` pair
is accepted by `DatasetCollection.crop` (built once and reused across
timesteps) and by `Dataset.io.read_array` (for a windowed read).

### Which cells a polygon keeps

A polygon keeps the cells whose centre it holds. On a coarse grid that loses much of the edge, and a polygon that is
smaller than a cell may hold no centre at all. `all_touched=True` keeps every cell that the polygon touches:

```python
ds.spatial.crop(basin)                      # the cells whose centre is in the basin
ds.spatial.crop(basin, all_touched=True)    # every cell that the basin touches
```

`touch=False` keeps fewer cells: of those whose centre the polygon holds, only the ones that lie wholly inside its
bounding box. A polygon whose box holds no whole cell raises a `ValueError`.

`NetCDF.crop` and `DatasetCollection.crop` take both. `all_touched=True` cannot be combined with `touch=False`, or with
a raster mask, which says itself which cells to keep. A `bbox` keeps every cell that it overlaps, on a raster, a cube
and a collection alike.

A polygon mask without a CRS is read in the CRS of the raster, as a `bbox` without `epsg` is.

### What a crop declares

The result declares the value its excluded cells hold, which is not always the source's. A band whose own
sentinel is storable keeps it. A band that declares none, or one that it cannot store — `NaN` on an integer
band — has one derived against its own data: the first value that fits the dtype and occurs nowhere in the cells
of the crop. Bands of one type share it. A floating band always gets `NaN`. A polygon and a raster mask answer
the same way, so the cells outside a polygon never read as measurements.

A band that uses every such value, such as a byte image that holds all 256, has none to spare. A polygon crop
then marks the excluded cells with a mask, which `io.read_array(masked=True)` honours, and a raster mask raises
a `NoDataValueError`. A declared value of `Int64` or `UInt64` beyond `2**53` cannot reach GDAL, which takes it
as a C double, so the cells outside a polygon are then left as GDAL fills them.

Three consequences worth knowing before you index against a result:

- the output can be **smaller** than the mask's extent, because rows and columns lying entirely outside it are
  trimmed once the result declares a sentinel the trim recognises. Only that border goes: a row or column without
  data between two parts of the data stays, so every cell keeps its place;
- a crop with a raster mask raises `NoDataValueError` when a band holds every candidate sentinel and no value
  is free to mark a cell as absent. It does **not** derive from `ValueError`;
- finding a free value reads the cells of the crop once more, for a band of whole numbers that declares no
  no-data value. Declare one to avoid that.

```python
from pyramids.dataset import Dataset

ds = Dataset.read_file("dem.tif")

# bbox in the dataset's own CRS
ds.spatial.crop(bbox=(6.8, 50.3, 7.2, 50.6))

# bbox in WGS84 against a Web-Mercator raster
ds.spatial.crop(bbox=(6.8, 50.3, 7.2, 50.6), epsg=4326)
```

`mask=` and `bbox=` are mutually exclusive. If you need the underlying
one-row `FeatureCollection` for other ops, build it with
`FeatureCollection.from_bbox((W, S, E, N), epsg=…)`.

## Reproject — `to_crs(...)`

`Dataset.spatial.to_crs(crs)` reprojects to any CRS form (an EPSG int, an authority string like
`"EPSG:3857"`, a WKT/PROJ4 string, or a `pyproj.CRS`). By **default**
(`maintain_alignment=False`) it returns a **lazy** reprojected view — an in-memory warped
VRT where nothing is resampled until a window is read, so a windowed read warps only that
window (ideal for tile serving and partial reads). Pass `maintain_alignment=True` to
**materialise** a reprojected raster that keeps the source row/column count.

```python
from pyramids.dataset import Dataset

ds = Dataset.read_file("dem.tif")                   # e.g. EPSG:4326
lazy = ds.spatial.to_crs(3857)                      # default: lazy VRT, warps on read
tile = lazy.io.read_array(bbox=(...), epsg=3857)    # this window is warped on demand
aligned = ds.spatial.to_crs(3857, maintain_alignment=True)  # materialised, same shape
```

> `warped_view` is deprecated (removed in 0.90.0) — it was only `to_crs`'s default lazy path
> with multithreading forced on. Use `to_crs(crs, multithread=True)` instead. The CRS argument
> was once `to_epsg`; it is now `crs` (`to_epsg=` still works but is deprecated).

`to_crs` takes a `method=` resampling name, and `cell_size=` / `bbox=` to fix the output
grid resolution and extent up front, plus `multithread=` for GDAL's threaded warper.

### The cells that the raster does not reach

A reprojected raster lies tilted inside its new box, so the corners of the box hold no data, and the grid that
`align` puts a raster on can reach beyond it. Those cells get the no-data value of the raster. A raster that
declares none gets a value that its data does not use, and the result declares it: `NaN` for floats, and for
whole numbers a value that no band holds, such as -9999. GDAL would write `0` there, which reads as a
measurement.

```python
warped = ds.spatial.to_crs(3035)
warped.no_data_value                 # (-9999,) for an int16 raster that declared none
warped.io.read_array(masked=True)    # the corners are masked
```

Finding that value reads a raster of whole numbers once, so declare a no-data value on it to keep `to_crs`
lazy. A band that uses every such value, such as a byte image that holds all 256, gets a mask of the empty
cells instead. They hold `0`, and a masked read, a copy and a saved file honour the mask. An image with an alpha
band keeps that band, which is `0` in these cells.

A variable of a whole NetCDF store cannot keep a mask, so `nc.to_crs(...)` and `nc.crop(...)` warn in that case.
Call them on `nc.get_variable(name)` to keep it. A file that `DatasetCollection.to_netcdf` writes has no mask either.

::: pyramids.dataset.engines._Spatial
    options:
        show_root_heading: true
        show_source: true
        heading_level: 3
        members_order: source
