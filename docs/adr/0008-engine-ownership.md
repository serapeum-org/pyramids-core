# ADR 0008 — Which class owns an operation, and which has engines

**Status:** Accepted · **Date:** 2026-12-27 · **Issue:** #2058

## Context

Operations are grouped behind accessors: `ds.spatial.crop(...)`, `nc.selection.sel(...)`, `collection.series.mean()`.
An accessor returns an *engine*, a small class that holds one family of operations. The shape is the same everywhere.
What sits behind it is not. Lines of code, without docstrings, comments and blank lines, at `70f680620`:

| Class | Accessors | Engine members | In the engines | In the class | Ratio |
|---|---|---|---|---|---|
| `Dataset` | 10 | 135 | 6752 | 1361 | 5.0 |
| `MeshDataset` | 10 | 154 | 2672 | 2722 | 0.98 |
| `NetCDFBase`, without what it inherits | 5 | 65 | 1459 | 4527 | 0.32 |
| `DatasetCollection` | 5 | 29 | 63 | 1633 | 0.04 |
| `FeatureCollection` | 0 | 0 | 0 | 1012 | — |
| `SamplingDataset` | 0 | 0 | 0 | 728 | — |
| `LabeledDataset` | 0 | 0 | 0 | 633 | — |

All 29 engine members of `DatasetCollection` only call the collection's method of the same name. Four members of the
raster and NetCDF engines do the same: `glyph.plot`, `glyph.animate`, and `io.read_array` and `io.to_file` on
`NetCDFBase`. Nothing said whether that was a finished state, or whether the last three classes should have accessors.

## Decision

**1. Four classes have engines: `Dataset`, `NetCDFBase`, `MeshDataset` and `DatasetCollection`.** Each has several
families of operations, and a new operation on one of them goes on an engine.

**2. The engine holds the implementation.** The class keeps construction, properties, and methods that are one call to
an engine. An accessor exists once it owns something, so an engine member that only calls the same operation on its
class is unfinished work and not a pattern to copy.

- The ones that exist are listed by name in `tests/guards/test_engine_ownership.py`. The list can shrink. A new entry
  fails the guard.
- The 29 of `DatasetCollection` stay until their code moves, which is separate work. The other four were turned round
  in #2059, so the class now calls the engine.
- The 27 analytics along time, such as `cumsum` and `rolling`, had no accessor. They are implemented on `series` since
  #2087, and the collection calls them.
- The direct methods of `NetCDFBase`, such as `nc.sel(...)`, are the other direction, class to engine. They are
  supported and stay. See [where an operation lives](../reference/netcdf/public-api.md).

**3. `FeatureCollection`, `SamplingDataset` and `LabeledDataset` have no accessors, on purpose.**

- `FeatureCollection` is a `GeoDataFrame`. Its operations stand beside the geopandas ones on the same object, and an
  accessor would split that in two.
- The other two are small containers with one family of operations: select, convert, write. An accessor would group
  nothing.
- Their longer operations are functions in their own modules, and the method calls the function.

If one of them grows a second family of operations, that is the time to look at this again.

**4. The three engine bases stay separate.** `_Engine` is bound to `RasterBase`, which is what lets the type checker
know the members of `self._ds`. `MeshDataset` and `DatasetCollection` are not rasters, so they have `_MeshEngine` and
`_CollectionEngine`. One shared base would have to give that bound up. What the three share is a contract:

- one slot, holding the object the accessor was read from;
- a plain reference and not a weak one, so `Dataset.read_file(path).io.read_array()` works on a temporary. The accessor
  is a property that builds a new engine each time and stores none, so there is no reference cycle.

## Consequences

- `Dataset` is the model to follow, and nothing on it changes.
- `NetCDFBase` keeps its public surface. No deprecation follows from this.
- A pull request that adds an accessor to one of the three classes in point 3, or an engine member that only calls back
  into its class, fails a test that points here.
