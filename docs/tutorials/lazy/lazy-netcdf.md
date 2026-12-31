# Lazy NetCDF — `NetCDF`

NetCDFs are typically the heaviest single files in a GIS pipeline —
reanalysis, climate projections, ocean models. Pyramids exposes four
native lazy entry points covering single-file reads, multi-file
stacks, and zero-copy Zarr-backed cube indexing — **no labeled-array
dependency in the lazy read path**, so installs stay slim and pyramids
stays a peer of the labeled-array stack rather than a consumer:

| Entry point                              | Use when                                        |
|------------------------------------------|-------------------------------------------------|
| `NetCDF.read_array(chunks=…)`            | One file, one variable, partial reads           |
| `NetCDF.open_mfdataset(paths, variable)` | Many files, one variable, stacked on time axis  |
| `NetCDF.to_kerchunk(path)`               | Emit a JSON index so downstream reads skip HDF5 |
| `NetCDF.combine_kerchunk(paths, ...)`    | Combine per-file manifests into one cube index  |

See [lazy-compute.md](lazy-compute.md) for schedulers and `configure`
basics.

Installing the extras:

```bash
pip install 'pyramids-lazy'   # read_array + open_mfdataset + kerchunk manifests (h5py)
```

## Reading one variable lazily

`NetCDF.read_array` preserves the legacy eager path on
`chunks=None`. Any other value flips to a dask-backed
`dask.array.Array` whose chunks are materialised on demand through
GDAL's MDArray reader:

```python
from pyramids.netcdf import NetCDF

nc = NetCDF.read_file("era5_t2m_2023.nc")

temp_lazy = nc.read_array("t2m", chunks={0: 24, 1: 256, 2: 256})  # (time, lat, lon)
temp_lazy.shape        # (8760, 721, 1440)
temp_lazy.chunks       # chunked tuples per axis
```

Chunk spec accepts the same *forms* as `Dataset.io.read_array`: `None`
(eager), `"auto"`, `-1` (single chunk), an int, a tuple, or a dict.
The two differ in how a dict's keys are read — see the end of this
section.

A dict's keys are **integer axis indices** in the variable's storage
order, counted from 0: `{0: 24}` chunks the first axis. Four
case-insensitive aliases are also accepted — `rows` (axis
`ndim - 2`), `cols` and `columns` (axis `ndim - 1`), and `bands` (the
leading non-spatial axis). Any other key raises `ValueError`, so a
**dimension name such as `"time"` or `"lat"` is not a valid key**.

The edges are sharper than that summary suggests, and all of these
raise rather than falling back:

- A negative index is rejected, so `rows` / `cols` are *not*
  interchangeable with `{-2: …}` / `{-1: …}`.
- `bands` needs exactly one non-spatial axis: it is "not meaningful"
  on a 2-D variable, and "ambiguous" on a variable carrying two or
  more non-spatial axes — a 4-D `(time, level, lat, lon)` cube, say.
  Every example on this page is 3-D, where `bands` is unambiguous;
  chunk a 4-D variable by integer axis index instead.
- `rows` / `cols` need at least 2-D.
- The aliases are fixed positions. They are never looked up against
  the variable's dimension names, so a variable that happens to have
  a dimension called `rows` still gets `ndim - 2` — which may not be
  that dimension's axis.

Note the asymmetry: `NetCDF.chunk(...).chunks` *reports* sizes keyed
by dimension name, but that mapping cannot be fed back into
`chunks=` unchanged.

**This key handling is the pyramids-lazy NetCDF path only.**
`Dataset.io.read_array` forwards its dict to dask's `normalize_chunks`,
which silently **ignores** any key it does not recognise — including
all four aliases above — instead of raising. There,
`chunks={"rows": 2048}` reads unchunked and tells you nothing.

### Native chunks = best default

Every variable has a preferred on-disk chunk size exposed via
`VariableInfo.block_size`. The default `chunks="auto"` respects it,
so if the file was written with `chunksizes=(1, 256, 256)`, that's
what pyramids picks. Overriding only pays off when your access
pattern is diagonal to the on-disk layout (for example, reading a
time-series for one pixel over a time-chunked file).

### `unpack=True` applies scale/offset lazily

NetCDF variables often store packed ints with `scale_factor` /
`add_offset` CF attributes. `unpack=True` applies the transformation
in the dask graph — no materialisation:

```python
temp_unpacked = nc.read_array("t2m", unpack=True, chunks={0: 24})  # 24 steps of axis 0
# temp_unpacked.dtype == float32, still lazy
```

### Locks

Same mechanism as `Dataset`: `lock=None` picks the right
`SerializableLock` or `dask.distributed.Lock` automatically.
`lock=False` opts into lock-free reads when you know each worker has
its own handle.

## Many files, one variable — `open_mfdataset`

Unlike the labeled-array stack's `open_mfdataset`, the pyramids helper is
deliberately narrow: one variable at a time, no "by_coords" inference, no combine
strategies. For the common hydrology / meteorology case — 365 daily
`noah_YYYYMMDD.nc` files, stack `precipitation`, reduce on time —
that narrowness is the whole point.

```python
from pyramids.netcdf import NetCDF

stack = NetCDF.open_mfdataset(
    "/data/noah_*.nc",           # glob string
    variable="precipitation",
    chunks={0: 1, 1: 256, 2: 256},   # per FILE: (time, lat, lon), 24 hourly steps
)

stack.shape          # (n_files, 24, H, W)
stack.mean(axis=(0, 1)).compute()   # climatological mean
```

Three arguments worth knowing:

- **`chunks=` describes one file's variable, not the stacked result.**
  It is forwarded to every per-file `read_array` call, so count its
  axes against a *single* file. The example above assumes each daily
  `noah_*.nc` holds a 3-D `(time, lat, lon)` variable with hourly
  steps, which is the usual LDAS/NLDAS layout — hence three axes and
  a `(n_files, 24, H, W)` stack.

  **Check your own files first**, because getting this wrong fails in
  two different ways. Too many axes raises, which is the harmless
  case: against files holding a bare 2-D `(lat, lon)` grid the spec
  above gives
  `ValueError: chunks dict axis 2 out of range for ndim=2`. Too few
  is the dangerous one — it is silent. Passing `{0: 256, 1: 256}` for
  the 3-D variable here lands the two entries on *time and lat*
  instead of lat and lon, leaving lon unchunked entirely; the stack
  shape is unchanged and nothing warns.
  `nc.get_variable("precipitation").read_array().ndim` on one file
  settles it.

  The file axis the stack adds at axis 0 is created by the stacking
  itself and cannot be addressed through `chunks=` at all. Beyond
  that, pick sizes that align with the per-file layout or every read
  pays for re-chunking.
- `parallel=` is deprecated and inert. It is still accepted, but
  passing a truthy value only emits a `DeprecationWarning` — the
  per-file lazy read already parallelises chunk reads at compute
  time. Drop it from existing calls.
- `preprocess=` applies a user callable to each `NetCDF` subset
  before its array is extracted. Useful for unpacking, cropping, or
  dropping auxiliary variables.

```python
def only_europe(nc):
    return nc.crop(bbox=(-10.0, 35.0, 30.0, 65.0))

stack = NetCDF.open_mfdataset(
    "/data/era5/*.nc",
    variable="t2m",
    preprocess=only_europe,
    parallel=True,
)
```

`paths` accepts a glob string, an explicit path, or a list of paths.
Glob inputs are expanded and sorted alphabetically so the stack
order is deterministic.

## Zero-copy cube indexing — kerchunk

A kerchunk manifest is a JSON document containing byte-range pointers
into each source file; no pixel data is moved. Downstream consumers
open the resulting archive as a lazy Zarr-backed dataset with
**zero rewrite** — the speedup is the avoided decode cost.

Emit a manifest for a single file:

```python
from pyramids.netcdf import NetCDF

nc = NetCDF.read_file("era5_2023.nc")
manifest = nc.to_kerchunk(
    "era5_2023.kerchunk.json",
    inline_threshold=500,     # embed chunks smaller than 500 bytes
    vlen_encode="embed",      # embed VLEN strings for compatibility
)
```

Combine many manifests into one cube index:

```python
from pathlib import Path

srcs = sorted(Path("/data/era5").glob("era5_*.nc"))
manifest = NetCDF.combine_kerchunk(
    srcs,
    "era5_cube.json",
    concat_dims=("time",),
    identical_dims=("lat", "lon"),
)
```

Consume the manifest with fsspec and a labeled-array Zarr reader:

```python
import fsspec
import xarray as xr

mapper = fsspec.get_mapper(
    "reference://",
    fo="era5_cube.json",
    remote_protocol="s3",
    remote_options={"anon": True},
)
ds = xr.open_zarr(mapper, consolidated=False)   # lazy, zero-copy
```

Kerchunk ships in `[lazy]`. `to_kerchunk` and `combine_kerchunk`
raise a branded `ImportError` naming the extra when it's absent.

### When to use kerchunk vs `open_mfdataset`

| You want…                                 | Reach for               |
|-------------------------------------------|-------------------------|
| One-off parallel read-and-reduce          | `open_mfdataset`        |
| A *reusable* index other tools can open   | `combine_kerchunk`      |
| Cloud data read through a labeled-array/fsspec reader | `combine_kerchunk` |
| Only pyramids consumers                   | `open_mfdataset`        |

## Handing a pyramids lazy array to a labeled-array library

Pyramids deliberately does **not** register as an
``engine=`` for a labeled-array `open_dataset`. It is a peer of the
labeled-array stack, not a backend beneath it. If your pipeline ends there
anyway, use `NetCDF.to_xarray()` for an eager conversion, or wrap pyramids'
lazy array in a labeled-array `DataArray` yourself:

```python
import xarray as xr

from pyramids.netcdf import NetCDF

nc = NetCDF.read_file("era5_2023.nc")
arr = nc.read_array("t2m", chunks={0: 24, 1: 256, 2: 256})  # (time, lat, lon)
# arr is a dask.array.Array read via pyramids' CachingFileManager.

da = xr.DataArray(arr, dims=("time", "lat", "lon"), name="t2m")
```

You keep pyramids' `CachingFileManager` + `SerializableLock`
semantics (handle pooling, distributed-safe pickling) on the read
side, and the labeled-array ergonomics on the downstream side — no backend
adapter layer in between.

Install: `[lazy]` pulls `kerchunk` + `h5py`; add the labeled-array library
(a peer dep, not a pyramids extra — `pip install xarray`) if you want a
labeled-array `DataArray` / `.to_xarray()` / `.from_xarray()`.

## A worked pipeline — ERA5 on AWS

```python
from pyramids import configure
from pyramids.netcdf import NetCDF

configure(cloud_defaults=True, aws={"aws_unsigned": True})

nc = NetCDF.read_file(
    "https://era5-pds.s3.amazonaws.com/2020/01/data/air_temperature_at_2_metres.nc",
)

# 1. Check metadata cheaply.
nc.variable_names

# 2. Read one month, 6 hours at a time, 256x256 spatial chunks.
temp = nc.read_array(
    "air_temperature_at_2_metres",
    chunks={0: 6, 1: 256, 2: 256},   # (time, lat, lon)
)

# 3. Monthly mean on time axis — builds dask graph.
monthly = temp.mean(axis=0)

# 4. Materialise — single parallel compute.
monthly_np = monthly.compute()
```

The full notebook at
`docs/examples/netcdf/dask-lazy-netcdf.ipynb` adds plotting, writes
the output to a local Zarr store, and demonstrates the equivalent
kerchunk-based path.

## Minimal-install behaviour

Calls that need dask raise an `ImportError` naming the `[lazy]`
extra:

```text
ImportError: dask is required for lazy NetCDF reads; install pyramids-lazy
```

Calls that need kerchunk name `[lazy]`. `NetCDF.to_xarray()` /
`.from_xarray()` name the labeled-array library (a peer dep, `pip install xarray`).
The eager `NetCDF.read_array(chunks=None)` path is always available and does
not touch dask / the labeled-array stack / kerchunk.

## UGRID unstructured grids

`MeshDataset` (FVCOM, SCHISM, ADCIRC, Delft3D) has one lazy entry
point in core: `open_mfdataset(..., chunks=...)` forwards to the
compute backend. It needs a `pyramids-lazy` providing
`open_mesh_mfdataset`, and raises a branded error naming the upgrade
when the installed one does not; every other `MeshDataset` read is
eager. The rest of lazy UGRID is tracked as a
follow-on. The
`docs/examples/netcdf/ugrid/dask-lazy-ugrid.ipynb` notebook shows how
to layer dask on top of the eager `MeshDataset` manually using
`dask.delayed` for FVCOM NECOFS OPeNDAP endpoints; that path works
today but isn't yet a first-class pyramids API.
