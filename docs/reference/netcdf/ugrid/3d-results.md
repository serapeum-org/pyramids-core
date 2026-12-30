# 3-D results fidelity: active masks and ragged layers

Hydrodynamic mesh results carry two kinds of structure a plain `(time, layer, element)` block
cannot represent faithfully. `MeshDataset` models both, additively — a 2-D mesh or a
uniformly-layered one behaves exactly as before, and every accessor below is inert until the
relevant structure is present.

## Per-timestep active (wet/dry) mask

A cell in a flood or coastal model can be **wet** at one step and **dry** at the next. Folding
"dry" into `nodata`/`NaN` is lossy and irreversible: a consumer can no longer tell a dry cell
from one whose value is genuinely missing, and derived quantities such as a wetted-area time
series are destroyed. pyramids keeps the mask as a first-class field on
[`MeshVariable`](models.md), separate from `nodata`.

```python
import numpy as np
from pyramids.netcdf.ugrid import MeshDataset

ds = MeshDataset.read_file("flood_map.nc")

# The mask as read — True = active/wet, never applied to the values on its own.
mask = ds.topology.active_mask("water_depth")        # (n_element,) or (n_time, n_element), or None

# Opt in to treat dry as missing: dry cells become NaN on top of the nodata blanking.
wet_only = ds.analysis.masked_values("water_depth")  # dry AND missing are NaN; still distinguishable
```

Key properties:

- `MeshVariable.active` is `None` by default. A static mask is `(n_element,)`; a per-step mask is
  `(n_time, n_element)`. `True` means active/wet.
- The mask **rides through the shape-preserving selections** — `sel_time`, `sel_time_range`,
  `isel(time=…)`, `isel(element=…)`, and the element-subsetting spatial ops — sliced to match the
  data. A time **reduction** (`mean`, `sum`, …) drops a per-step mask (it no longer aligns) while
  keeping a static one.
- It is applied to the values **only on demand**, through `masked_values()` or the
  `apply_active=` flag on the internal per-element reader — never by default. "Dry" stays
  observably different from "missing".

## Ragged (per-column) vertical layers

A genuinely 3-D mesh usually has a **different number of active layers per column**: a deep
channel column may carry ten layers, a shallow one two. That data is ragged — a flat
`(time?, n_volume)` array indexed through CSR-style offsets — not a rectangular
`(layer, face)` block. [`VolumeTopology`](models.md) carries the map from faces to that flat
volume axis, and a variable on the new `location="volume"` is indexed through it.

```python
from pyramids.netcdf.ugrid import VolumeTopology

ds = MeshDataset.read_file("estuary_3d.nc")
ds.volume_topology          # VolumeTopology, or None for a 2-D / uniform mesh
ds.n_volume                 # total volumes, or None
ds.n_layer                  # the MAX layer count over the columns (documented), for a ragged mesh

# The k-th layer per column as a 2-D face field; columns shallower than k+1 layers are NaN,
# never silently padded.
surface = ds.selection.isel_layer(0)              # -> location="face", shape (time?, n_face)
bed_slice = ds.selection.collapse_layer(2)        # the explicit 2-D collapse (alias of isel_layer for faces)
```

`VolumeTopology` is the CSR layout the finite-volume codes use:

- `layer_count` — `(n_face,)` int, active layers per column.
- `volume_offset` — `(n_face + 1,)` int, offsets into the flat volume axis, so face `f` owns
  volumes `volume_offset[f] : volume_offset[f + 1]`, bottom layer first.
- `layer_z` — optional `(n_volume,)` float, each volume's vertical coordinate.
- `interface_z` — optional `(n_volume + n_face,)` float, each layer interface's coordinate.

Its invariants (`volume_offset` starts at 0, is non-decreasing, and its gaps equal
`layer_count`) are validated at construction, so a malformed topology fails early rather than at
use. `to_dataframe()` lays a ragged variable out one row per volume, carrying the column
(`element`) and the 0-based `layer` within it — no row is fabricated for an absent layer. The
uniform-layer path (`n_layer`, `isel_layer`, `sel_layer`, `layer_values`) is unchanged whenever
no `VolumeTopology` is set.

## The vertical coordinate of a uniform-layer mesh

A layered variable reads as `(time, layer, element)`, also when the file stores `(time, element, layer)`, as D-Flow FM
does.

A uniform-layer 3-D map — every column the same layer count, which is what D-Flow FM writes —
has no `VolumeTopology`, so it has no `layer_z`. Its vertical coordinate instead comes back as
`layer_coordinate`, read from whichever variable the file declares with a CF
`ocean_sigma_coordinate`, `depth`, `altitude` or another CF vertical `standard_name`:

```python
ds = MeshDataset.read_file("fm3d_map.nc")

ds.n_layer                  # 4 — how many layers a variable has
ds.layer_coordinate.values  # array([-0.875, -0.625, -0.375, -0.125]) — where they are
ds.layer_coordinate.standard_name   # 'ocean_sigma_coordinate'
ds.layer_coordinate.units           # '1'   ('m' for a z-level coordinate)
ds.layer_coordinate.positive        # 'up'  — needed to read the sign of the values

# Select by coordinate value rather than by position:
ds.selection.sel_layer(-0.625)      # the second layer, axis collapsed

# A position still works on that same file: 1 is not one of the sigma levels, so sel_layer
# falls through to the layer positions and selects what isel_layer(1) would.
ds.selection.sel_layer(1)           # layer position 1, axis collapsed
```

It is matched on the CF `standard_name` rather than a reserved variable name, because this reads
foreign files where only the attribute is portable. A file declaring the layer *interfaces* as
well as the centres matches twice under the same `standard_name`; the centres (the shorter of the
two) win, since the layered results sit on them. In a multi-topology file each mesh resolves to
its own coordinate — FM qualifies both the variable and its dimension (`mesh2d_layer_sigma` over
`nmesh2d_layer`) — and a mesh whose file-mates own every candidate gets `None` rather than a
neighbour's coordinate.

Reading a coordinate therefore only *adds* selection by value; it never takes positional
selection away, which is what `sel_layer` meant on every file-read mesh before and what
`pyramids mesh select sel-layer --value` passes. A value that is neither one of the layer labels
nor a layer position raises, and the message names both lists.

A derivation keeps the coordinate when the vertical axis survives and adjusts it when it does
not: `copy`, attribute edits, `spatial.crop` and `spatial.to_crs` keep it (they move elements,
not layers); `selection.isel_layer` slices it to the layers it selected, or drops it when a
scalar index collapses the axis; `sel_layer` always collapses, so it always drops it.

`layer_coordinate` and `VolumeTopology.layer_z` are the uniform and ragged halves of the same
idea, and a mesh has at most one of the two. `volume_topology` and `n_volume` stay `None` for a
uniform-layer mesh — that is their documented contract, not a gap.

## On-disk layout

All three features — the active mask, the ragged `VolumeTopology` and the uniform-layer
`layer_coordinate` — round-trip through the built-in NetCDF writer/reader, using companion
variables so an older reader still sees a valid UGRID file and simply ignores them. The
xarray/Zarr bridge carries the first two only: `interop.to_xarray` leaves the vertical
coordinate variable out, so `from_xarray` answers `layer_coordinate = None` (`n_layer` survives
either way). Round-trip a vertical coordinate through `io.to_file` / `read_file`, not through
xarray.

| Companion | Role attribute (`pyramids_role`) | Shape | Purpose |
|---|---|---|---|
| `<var>_active` | `active_mask` | `(n_element,)` or `(n_time, n_element)` | a variable's wet/dry mask; `Int8`, with `ancillary_for = <var>` naming the variable it masks |
| `<mesh>_layer_count` | `layer_count` | `(n_face,)` | active layers per column |
| `<mesh>_volume_offset` | `volume_offset` | `(n_face + 1,)` | CSR offsets into the volume axis |
| `<mesh>_layer_z` | `layer_z` | `(n_volume,)` | per-volume vertical coordinate (optional) |
| `<mesh>_interface_z` | `interface_z` | `(n_volume + n_face,)` | per-interface vertical coordinate (optional) |
| `<mesh>_layer_coordinate` | — (CF `standard_name`) | `(n_layer,)` | uniform-layer vertical coordinate |

The mask companion carries **no** `location`/`mesh` attribute, so the topology parser never
mistakes it for a data variable; it is re-attached to its variable by the `ancillary_for`
attribute, and the main variable also gains a CF `ancillary_variables` attribute pointing at it.
The volume arrays are found by name and `pyramids_role`. The layer coordinate is the one
exception to that: it carries no `pyramids_role` and is found by its CF `standard_name`, because
the reader has to recognise the same thing in a foreign file that never heard of pyramids. It
keeps the source variable's own name when the file supplied one (`mesh2d_layer_sigma` for a
D-Flow FM map), falling back to `<mesh>_layer_coordinate`, and sits on its own `<mesh>_nLayers`
dimension rather than the layered data's layer dimension — which is why that per-mesh name
matters to the scoping.

## Downstream

These are the two 3-D results-fidelity models that unblock true-3D reading in the `pyramids-mesh`
driver plugins (TUFLOW FV, XMDF, DFSU). Once the `pyramids-mesh` floor is bumped, those drivers
populate `MeshVariable.active` directly instead of the interim `<var>_active` sibling variable,
and build a `VolumeTopology` for genuinely 3-D files instead of reading only the 2-D slice.
