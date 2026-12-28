# Writing a mesh driver

pyramids reads and writes UGRID NetCDF itself. Every other unstructured-mesh format — 2DM,
Selafin, DFSU, XMDF, PLY and the rest — is read by a separate distribution that registers a
**driver** with pyramids. This page is the contract such a distribution implements.

The dependency runs one way: your package imports pyramids' mesh types and builds them, and
pyramids never imports your package. It knows only the entry-point group name.

## Registering

Declare one entry point per driver in the `pyramids.mesh_drivers` group. The value is a **class**,
which pyramids instantiates with no arguments:

```toml
# your-package/pyproject.toml
[project.entry-points."pyramids.mesh_drivers"]
selafin = "your_package.drivers.telemac:SelafinDriver"
2dm     = "your_package.drivers.sms:TwoDmDriver"
```

A class rather than a function, because `can_open` matters: several of these formats share
`.dat`, `.mesh` and `.out`, so a suffix alone cannot identify one.

## The contract

```python
from pyramids.netcdf.ugrid import MESH_DRIVER_API_VERSION

class SelafinDriver:
    name = "selafin"                      # unique; the value accepted by `driver=`
    long_name = "TELEMAC Selafin/Serafin"
    suffixes = (".slf", ".ser", ".res")   # lowercase, dot-prefixed
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"read_mesh", "read_data", "lazy_data"})

    def can_open(self, path: str) -> bool: ...
    def read(self, path, *, mesh_name=None, lazy=True, **options): ...
    def read_data(self, path, dataset, *, lazy=True): ...   # only for "needs_mesh";
                                                           # -> dict[str, MeshVariable]
    def mesh_names(self, path: str) -> list[str]: ...
    def write(self, dataset, path, **options) -> None:      # only for "write_mesh"
        ...
```

`can_open` and `mesh_names` are required of **every** driver: pyramids calls both whatever the
capabilities say. `can_open` must **never raise** — an empty file, a directory, or a file of
another format all answer `False` — and must not read the whole file. A raising `can_open` is
treated as declining the file, with a warning naming your driver.

### Capabilities

`can_open` and `mesh_names` are required of **every** driver, whatever it declares, because
pyramids calls both unconditionally. Beyond those, four tokens **gate behaviour**, and three of
them also require a method:

| Token | Effect | Method required |
|---|---|---|
| `read_mesh` | the file carries a topology and `read` builds it | `read` |
| `needs_mesh` | the file carries **values only**; `read_data` supplies them | `read_data` |
| `write_mesh` | `to_file(driver=…)` will call this driver | `write` |
| `write_data` | `write` persists variables; without it a write warns they were dropped | none — it describes what `write` already does |

The other three are **declarative** — they describe your driver in `info(drivers=True)` and in
your documentation, and pyramids does not branch on them:

| Token | Meaning |
|---|---|
| `read_data` | the driver produces data variables, not just a frame |
| `lazy_data` | `lazy` is honoured with a real deferred loader. pyramids forwards `lazy` to every driver regardless, so declare this only if you act on it |
| `multi_mesh` | `mesh_names` can return more than one entry. Every driver is asked, not only these — a single-mesh format returns a one-item list |

A driver declares **exactly one** of `read_mesh` or `needs_mesh`. Declaring neither, or both, is a
registration error.

### Results-only formats

Not every mesh file contains a mesh. An SMS `.dat`, an XMDF and an XDMF carry values that must be
paired with a topology loaded from somewhere else. Such a driver declares `needs_mesh`, leaves
`read` raising, and implements `read_data`:

```python
mesh = MeshDataset.read_file("domain.2dm")
result = mesh.variables.attach_data("velocity.dat")
```

`read_data` returns **only the variables it read**, as a `dict[str, MeshVariable]` —
`attach_data` merges them onto the mesh. Do not return the merged dataset: that division is what
makes a name the mesh already defines an unambiguous collision, and it means your driver cannot
drop the mesh's own variables by rebuilding the mapping.

`read_data` must also **check the file's declared element count against the supplied mesh**, and
raise `ValueError` on a mismatch. That check is the only safeguard there is — a bare results file
carries nothing identifying the mesh it belongs to, so attaching it to the wrong one otherwise
produces a plausible and entirely wrong dataset. If the file declares no count, refuse it rather
than hoping.

## What a driver builds

Construct pyramids' own types and return them:

```python
from pyramids.netcdf.ugrid import (
    Connectivity, Mesh2d, MeshVariable, Mesh1d, MeshDataset,
)

MeshDataset(
    mesh=Mesh2d(
        node_x, node_y,
        face_node_connectivity=Connectivity(
            data=faces,                      # ALWAYS 0-indexed internally
            fill_value=-1,
            cf_role="face_node_connectivity",
            original_start_index=1,          # what the FILE used, so a write restores it
        ),
        edge_node_connectivity=...,          # needed for edge-located data
        crs=wkt_or_epsg,
    ),
    data_variables={"water_level": MeshVariable(...)},
    global_attributes={"Conventions": "UGRID-1.0", "source": "TELEMAC Selafin"},
    topology_info=None,                      # see below
    crs_wkt=wkt,
    file_name=str(path),
)
```

A format with no NetCDF variables to name — a 2DM or a Selafin — passes `topology_info=None`,
which `MeshDataset` documents as the value for a mesh built from arrays. Synthesise
UGRID-conventional names only if you want `to_file()` to write a tidy NetCDF afterwards, and then
make them match what the writer actually emits.

Return a [`Mesh1d`][pyramids.netcdf.ugrid.Mesh1d] for a file whose topology dimension is 1 —
2DM's `E2L` line elements, or FLO-2D's and 3Di's 1D domains. `MeshDataset.read_file` refuses a bare
`Mesh1d` from a driver rather than hand back the wrong type; `Mesh1d.read_file` is where it is read:

```python
from pyramids.netcdf.ugrid import Mesh1d

network = Mesh1d.read_file("channels.2dm")
```

A driver may serve both: return a `Mesh1d` when the file declares `topology_dimension == 1` and
a `MeshDataset` otherwise. Each entry point checks what it received and names the other one if it
is the wrong shape. To return a 1D mesh with its results, wrap the `Mesh1d` in a `MeshDataset`.

pyramids reads a 1D UGRID `.nc` file without a driver. A driver that claims `.nc` is still asked first by
`Mesh1d.read_file`. `MeshDataset.read_file` asks it only for a file the built-in reader cannot build a mesh from: one
without a topology, or a 1D one without edges or without x and y for its nodes.

### Five invariants — each fails silently

These produce **wrong numbers rather than an exception**, so each needs its own test in your
package:

| # | Invariant | Why |
|---|---|---|
| 1 | `Connectivity.data` is 0-indexed | `original_start_index` only *records* the file's base |
| 2 | Faces are fill-padded, never ragged | mixed triangles and quads is normal; rows are `max_nodes` wide |
| 3 | `fill_value` must not collide with a valid index | `-1` is the safe choice; never `0` on a 0-based array |
| 4 | Face winding is counter-clockwise | area, centroid, `polygonize` and `voronoi` all assume it |
| 5 | `MeshVariable.shape` is correct before any lazy load | the whole along-time API trusts it without forcing a read |

### Lazy reads

`MeshVariable._loader` is a zero-argument callable, resolved once by `.data` and cached. Set
`shape` from the file header and defer the values:

```python
MeshVariable(
    name="water_level", location="face", mesh_name="mesh2d",
    shape=(n_time, n_face),              # correct BEFORE the loader runs
    _loader=lambda: _read_slab(path, variable_index),
)
```

Close over the **path**, not an open file handle: the loader may run long after your `read`
returned, and on Windows a captured handle also keeps the file locked.

## How pyramids dispatches

`MeshDataset.read_file` resolves in this order:

1. `driver=` given — that driver, or `DriverNotExistError`. Never falls back. `driver="ugrid"`
   names pyramids' own reader, which is why `ugrid` is in `RESERVED_NAMES` and a plugin cannot
   take it.
2. A `/vsi` path or a NetCDF suffix (`.nc`, `.nc4`, `.nc3`, `.cdf`, `.netcdf`) — the built-in
   reader. **No driver discovery runs**, so a NetCDF read costs nothing.
3. Otherwise, the drivers claiming the suffix, each asked `can_open`; the first match wins, ties
   broken by registration order.
4. Nothing claimed it — the built-in reader anyway, so a NetCDF file under an unusual suffix still
   opens as it always did.
5. That failed too — `UnsupportedMeshFormatError`, naming the built-in reader, every installed
   plugin and its suffixes.

`to_file` never infers a driver from the suffix: `to_file("mesh.slf")` writes NetCDF unless you
pass `driver="selafin"`. `**options` reaches your `write` uninterpreted.

`**options` reaches your `read` the same way, from `read_file`, `read_all`, `open_mfdataset` and
the `Mesh1d` / `Network` / `Mesh1d2d` / `Mesh3d` readers. Opt into the names you document and
ignore the rest. It exists for a setting the format cannot supply itself — a `.FED` that stores
projected metric coordinates but declares no authority, say, where the caller knows the
projection and nothing in the file does:

```python
mesh = MeshDataset.read_file("run.fed", driver="riverflow2d", crs=28992)
```

pyramids widens the call only when the caller passed options, so a `read` written before this
existed is still *called* correctly. If you annotate your class as a `MeshDriver`, though, add
`**options` to `read` or a type checker reports it as an incompatible member — that is the one
plugin-visible break in this change.

Options are rejected rather than ignored when no driver handles the read: the built-in UGRID
reader interprets none, so passing `crs=` to a file it reads itself raises `TypeError`. A file
that opens as NetCDF but declares no UGRID topology falls back to a driver, and that driver does
receive the options.

`lazy` is forwarded to `read` and `read_data` from every entry point that takes it —
`read_file`, `read_all`, `attach_data` and `Mesh1d.read_file`. The built-in UGRID reader is
always lazy and raises `TypeError` on `lazy=False` rather than ignoring it.

## Reading a 1D model

A 1D model is two topologies: the `mesh1d` discretisation and the `network1d` branch layer it is
measured along. Build both rather than hand-rolling the branch layer's UGRID variables —
serialization belongs to pyramids-core, and a driver that writes its own `network1d` will drift
from the writer (ADR-0005):

```python
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.io import parse_network1d
from pyramids.netcdf.ugrid.models import MeshTopologyInfo

def read(self, path, *, mesh_name=None, lazy=True, **options):
    rg = ...                                   # your root group
    network = parse_network1d(rg)              # -> Network | None
    name = mesh_name or "mesh1d"
    info = MeshTopologyInfo(                   # name the discretisation explicitly
        mesh_name=name,
        topology_dimension=1,
        node_x_var=f"{name}_node_x",
        node_y_var=f"{name}_node_y",
        edge_node_var=f"{name}_edge_nodes",
        data_variables={},
        crs_wkt=wkt,
    )
    return MeshDataset(mesh=mesh1d, data_variables={}, global_attributes={},
                       topology_info=info, crs_wkt=wkt, network=network)
```

**Pass `topology_info`.** Without it the dataset falls back to the default topology name, so a 1D
discretisation is written to a variable called `mesh2d` (carrying `topology_dimension: 1`) beside a
correctly named `network1d` — measured. A D-Flow FM or HYDROLIB consumer looking the `mesh1d`
topology up by name will not find it. `Mesh1d.to_file()` builds this same `MeshTopologyInfo` for
you, which is why that entry point is unaffected; a driver constructing `MeshDataset` directly has
to supply it.

`parse_network1d` is the read counterpart of the branch-layer writer: it returns `None` when the
group declares no network, numbers branches positionally when the layer carries no `branch_id`,
and leaves `edge_length` as `None` when none is declared.

A dataset that carries a `network` writes it back without the caller re-supplying it — both
`io.to_file()` and `io.to_bytes()` resolve it, and it survives the dataset's derivations. To pass
one explicitly instead, use `Mesh1d.to_file(path, network=...)`.

## Failure handling

Every registration problem is a **warning, not an exception**: a driver that raises on import,
declares a different `api_version`, collides on a name, or names an unknown capability token is
skipped. One broken third-party package cannot stop a NetCDF file from opening.

Note that resolving the group imports and constructs **every** registered driver at once — it has
to, since your `suffixes` are an attribute of the instance and cannot be read without building it.
So your module is imported even when the file being opened is some other format. What is contained
is the *failure*, not the import.

That is also why a driver whose optional dependency is missing should import it at **driver-module
scope**, so the failure is contained to that one driver while every other keeps working. A plain
`try`/`except ImportError` is enough — your package needs nothing from pyramids' internals:

```python
# your_package/drivers/dhi.py
try:
    import mikeio
except ImportError as error:                       # pragma: no cover
    raise ImportError(
        "The DFSU driver needs mikeio: pip install 'your-package[dhi]'"
    ) from error
```

Import it at this module's top level rather than inside `read`: the registry loads a driver module
only when its suffix is wanted, so the cost is already deferred, and failing at import is what lets
pyramids skip the driver with a warning instead of raising mid-read.

## Compatibility

`MESH_DRIVER_API_VERSION` is bumped only on a breaking change to the member names above or to the
constructors a driver builds. A driver declaring a different value is skipped with a warning, so an
old plugin never breaks a pyramids upgrade — it stops being discovered until it is updated.

## Checking what is installed

Everything in the contract is re-exported from the package, so a driver never imports a private
module:

```python
from pyramids.netcdf.ugrid import (
    CAPABILITIES,               # the capability vocabulary
    ENTRY_POINT_GROUP,          # "pyramids.mesh_drivers"
    MESH_DRIVER_API_VERSION,
    NETCDF_SUFFIXES,            # what the built-in reader claims
    RESERVED_NAMES,             # names a plugin may not take
    MeshDriver,
    UnsupportedMeshFormatError,
    mesh_drivers,
)

mesh_drivers()                  # {name: driver}, discovered once and cached
dataset.info(drivers=True)      # the same list, in the dataset summary
```

::: pyramids.netcdf.ugrid
    options:
      members:
        - MeshDriver
        - mesh_drivers
        - UnsupportedMeshFormatError
