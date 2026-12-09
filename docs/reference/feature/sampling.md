# Sampling datasets — stations, cross-sections and zones carrying a series

A model writes two kinds of result. **Map** output — a value everywhere on the grid, per step — already has
homes: [`Dataset`](../dataset/index.md) for a raster, `MeshDataset` for an unstructured mesh. **History** output
does not: it is a series at a handful of named monitoring locations, with no grid at all.

`SamplingDataset` is that home. It holds two kinds of location against one shared axis, so a reader of a history
file has something real to return instead of faking a nodes-only mesh.

```python
from pyramids.feature import SamplingDataset, SamplingVariable, SeriesAxis, FeatureCollection
import numpy as np

gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]

level = SamplingVariable(
    name="waterlevel",
    location="station",
    shape=(200, 3),
    units="m",
    standard_name="sea_surface_height",
    _data=np.zeros((200, 3)),
)

series = SamplingDataset(
    stations=gauges,
    cross_sections=None,
    variables={"waterlevel": level},
    axis=SeriesAxis(values=np.arange(200.0), name="time"),
    crs_wkt=gauges.crs.to_wkt(),
)

series.station_names          # ['gauge_a', 'gauge_b', 'gauge_c']
series["waterlevel"].units    # 'm'
series.sel(names=["gauge_b"]) # a SamplingDataset holding just that gauge
series.reduce(how=np.mean)    # a FeatureCollection, one row per gauge
```

## Why two location kinds, and not one

A **station** is a point, and its value is a *sample at a location* — a gauge's water level. A **cross-section**
is a polyline, and its value is a quantity *integrated across the line* — discharge through a channel section.

They are modelled as two separate attributes, not one geometry set with a "kind" column, for two reasons:

- **Their counts are independent.** Three gauges and two cross-sections mean two value tables of different
  lengths, and one flat table cannot hold both.
- **Their semantics differ.** Interpolating between cross-sections is meaningless — a flux through one section
  says nothing about a point between two of them — and so is rasterizing them. A merged representation would
  silently permit both.

```python
series.n_station, series.n_section     # (3, 0)
series.station_names, series.section_names
series.to_feature_collection("cross_section", reducer=np.max)   # geometry stays a polyline
```

## The axis is not necessarily time

`axis_name` defaults to `"time"`, which is the common case, but the type does not require it. A single `Dataset`
has no time at all — its leading axis is **bands** — so a time-only parameter would need a breaking rename the
moment a raster becomes a producer.

```python
SeriesAxis(values=np.arange(7), name="band")
```

### All four CF layouts

CF conventions chapter 9 defines four `timeSeries` layouts. The two ragged forms collapse to one in-memory
shape — flat values plus CSR offsets — so three storage modes cover all four. The mode is **derived** from the
arrays, never declared, because a mode a caller passes can disagree with the arrays while one read off them
cannot.

| `layout` | `values` | `counts` | CF layout |
|---|---|---|---|
| `"orthogonal"` | 1-D, shared by every location | `None` | orthogonal multidimensional |
| `"incomplete"` | 2-D `(n_location, n_step)` | `None` | incomplete multidimensional |
| `"ragged"` | 1-D flat, `sum(counts)` long | per-location | contiguous / indexed ragged |

```python
ragged = SeriesAxis(values=np.arange(10.0), counts=np.array([2, 5, 3]))
ragged.layout            # 'ragged'
ragged.offsets.tolist()  # [0, 2, 7, 10]
```

Reading one location's run works the same whichever mode the dataset is in, so callers do not each write the
layout branch themselves:

```python
series.series_for("gauge_b", "waterlevel")   # that gauge's values, in axis order
series.axis_for("gauge_b")                    # its axis values, from the same offsets
```

## Depth

Both uniform and ragged vertical layering are supported, mirroring the distinction the mesh side already draws.

```python
from pyramids.base.vertical import LayerCoordinate, RaggedLayers

# uniform: every location on the same layers
LayerCoordinate(values=[-9.0, -6.0, -3.0], standard_name="depth", units="m")

# ragged: a deep gauge logs more layers than a shallow one
RaggedLayers(values=-np.arange(1.0, 10.0), counts=np.array([2, 4, 3]), standard_name="depth")
```

`n_layer` is `None` for **two** different reasons, which `layer_counts` distinguishes: a 2-D dataset has no
vertical axis at all, and a ragged one has layers but no single count, so reporting one number would be a lie.

```python
series.n_layer        # None for a 2-D dataset, an int for a uniform 3-D one
series.layer_counts   # one count per location, or None when there is no vertical axis
series.layers_for("gauge_b")                 # its depths, whichever mode
series.profile_for("gauge_b", "salinity")    # its columns, on a ragged-depth dataset
```

### One combination is refused

A ragged series axis and ragged layers **together** are not supported, and the refusal is deliberate rather than
an oversight. A ragged axis folds the location dimension into a flat observation dimension; ragged layers fold it
into a flat layer dimension. Use both and the layer extent varies *per observation*, which needs a nested ragged
structure — an offset per observation into a per-location layer run — not two parallel offset arrays.

Each raggedness works on its own. Use a ragged axis with uniform layers, or a shared/incomplete axis with ragged
layers; the error message says so.

## What the constructor refuses

These are checked at construction, not in a validator you have to remember to call, because the object is handed
to code that cannot re-check them — and the location-count case in particular reads back as *plausible* numbers
attributed to the wrong location.

| Refused | Why it matters |
|---|---|
| every location group `None` | nowhere for a value to live |
| a variable whose `location` names an absent group | unsatisfiable |
| a `location` outside `LOCATIONS` | a closed set, not an open vocabulary |
| `shape[0]` ≠ axis length | every slice would be misaligned |
| `shape[1]` ≠ that group's size | a 12-station file with a 13-column table is off by one station forever after |
| a group with no `name` column | selection by name is the capability this type exists for |
| an `active` mask whose shape ≠ the data's | it would blank the wrong elements |
| CRS disagreement between the groups and `crs_wkt` | a file has one CRS; `crs_wkt` is authoritative |
| a ragged axis together with `ragged_layers` | the vertical axis would be described twice |
| a per-location axis with **both** groups present | one `counts` array cannot describe two unrelated groups |
| ragged counts negative, or not summing to the values | offsets stop being monotonic, or a run overruns |

## CF `timeSeries` files

The data model lives in `pyramids.feature`; its CF encoding lives with the format, in `pyramids.netcdf`. One data
model, several serializations.

```python
from pyramids.netcdf.sampling_io import (
    write_cf_timeseries,
    read_cf_timeseries,
    sniff_timeseries_layout,
)

write_cf_timeseries(series, "gauges.nc")                          # orthogonal, from a shared axis
write_cf_timeseries(ragged_series, "obs.nc", ragged_form="indexed")
sniff_timeseries_layout("obs.nc")                                  # 'indexed_ragged'
back = read_cf_timeseries("obs.nc")
```

The layout is read off the file, not passed in. Both ragged encodings read into the same in-memory shape, because
they are two encodings of one thing; use `sniff_timeseries_layout` when you need to know which a file used.

A cross-section-only dataset is **refused** by the writer: CF `timeSeries` describes measurements at points, and
writing a polyline's vertices as stations would claim measurements at points that were never measured.

A **mixed** dataset is written, but only its stations: CF `timeSeries` has no encoding for a quantity integrated
across a polyline, so every cross-section variable is dropped and a `UserWarning` names what was left out. Reading
such a file back therefore gives a station-only dataset. Writing both kinds needs a second featureType in one file.

A dataset whose **station** variables carry more than one level is refused. A series of profiles is CF's
`timeSeriesProfile` featureType — a different layout with its own level dimension, and a second set of offsets for
ragged depth — which this writer does not implement.

A **single** level is written normally, so selecting one is a real way out rather than advice that loops back to the
same error:

```python
write_cf_timeseries(series.isel(layer=[1]), "level1.nc")   # the chosen level, written as a plain series
```

For **ragged** depth there is no single level to select — each location has its own number of layers — so the
refusal points at `profile_for(name, variable)` instead. A vertical coordinate that no station variable uses is not
a reason to refuse: nothing written depends on it.

The same rule applies to `reduce()` / `to_feature_collection()`: a feature column holds one value per location, so
a variable with several levels is refused rather than collapsed by a guess. The surface, the bed and a
depth-average are all defensible, and picking one silently would attribute a number nobody asked for.

!!! note "Validation against third-party output"
    The reader has been checked against a real NCEI CF `timeSeries` template file, which found three defects our
    own round trip could not: the station identifier was located by the **name** this writer gives it rather than
    by `cf_role = "timeseries_id"`, which CF is what actually marks it; a **numeric** identifier was not handled
    (CF does not require text, and `MDArray.Read()` returns raw bytes for a numeric array); and a per-instance
    coordinate such as `z` was read as a one-step data variable instead of as station metadata.

    That file is **not** committed here — its own `license` attribute reads "Freely available", which is not a
    public-domain dedication. The tests reproduce its shape with files built directly through GDAL instead, so
    they exercise the same contract without redistributing anyone's data. A real file may still use spellings
    these functions do not yet accept; the three above are the ones found so far.

## Reading other formats

pyramids ships no sampling reader: the formats are model-specific and live in plugins. A reader registers a class
in the `pyramids.sampling_drivers` entry-point group, and `SamplingDataset.read_file` dispatches into it.

```python
SamplingDataset.read_file("model_his.nc", driver="delft3d-fm")
```

This is its **own** group, not the mesh one. A `read_file` in `pyramids.feature` cannot call into
`pyramids.netcdf.ugrid`'s registry — that is an upward import which closes a cycle — and the repo already runs one
registry per domain (`pyramids.raster_drivers`, `pyramids.vector_drivers`, `pyramids.mesh_drivers`) over shared
machinery, so a fourth group costs a protocol and a group string rather than new discovery code. `MeshDriver` is
untouched.

`driver=` is currently **required**: nothing ships a sampling reader, and suffix-based selection on `.nc` would
collide with the mesh and NetCDF readers. The refusal says this rather than guessing.

## The three location kinds

`LOCATIONS` is the vocabulary, and it has three members. They differ in *how* a value relates to the geometry,
which is why one aggregate cannot stand in for another:

| Kind | Geometry | What a value means |
|---|---|---|
| `station` | point | the value sampled AT that point |
| `cross_section` | line | a flux integrated ACROSS the line |
| `zone` | polygon | a statistic aggregated OVER the area |

A `zone` group is passed as the keyword-only `zones=` argument, and `n_zone` / `zone_names` / `zones` read it
back. Because the meaning differs, a zone is not a station with a bigger footprint: filing polygons under
`stations` would make `station_names` answer with things that were never sampled at a point.

## Exporting to a DataFrame

`to_dataframe()` returns one row per `(location, step)` — or per `(location, step, layer)` where a variable
carries depth — with the location's `name` and `kind` in columns, so several kinds can share one frame:

```python
frame = dataset.to_dataframe()                   # long, the default
wide = dataset.to_dataframe(layout="wide")       # one column per location
```

`layout="wide"` indexes by the axis and gives one column per location. It is refused when the dataset cannot be
represented that way — more than one variable, or a ragged axis, where there is no single row per step to put a
location's value on. The long layout always works, which is why it is the default.

Both layouts blank a variable's declared `nodata` to `NaN`, so a fill value is never presented as a reading.

## Producing one from a raster

Two methods build a `SamplingDataset` by reading rasters at locations:

```python
series = dataset.analysis.extract_series(gauges)   # a Dataset: the axis is its bands
series = cube.analysis.extract_series(gauges)      # a DatasetCollection: the axis is its time
```

Points are sampled; polygons are aggregated with `reducer=` (any statistic `zonal_stats` accepts). Lines are
refused — a cross-section's flux is not something either method computes.

The two halves take different CRS policies, deliberately: a point set in another CRS is reprojected, while a
polygon set must already be in the raster's CRS. Reprojecting a zone boundary would change which pixels fall
inside it, so the aggregate would quietly cover a different area than the one drawn.

A `NetCDF` variable has the same method, and a `DatasetCollection`'s axis takes the cube's own time coordinate
when it has one, named `time`; otherwise the axis is positional and named `band`.

## See also

- [Writing a vector driver](writing-a-vector-driver.md) — the sibling hook, and the pattern `SamplingDriver`
  mirrors
- [Feature overview](index.md) — `FeatureCollection`, which carries each location group's geometry and CRS
- [CRS helpers](../base/crs.md)
