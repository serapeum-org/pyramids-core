"""CF axis-role detection helpers extracted from the NetCDFBase class (ARC-37).

Pure functions that classify an MDArray dimension as the longitude (`"X"`) or latitude (`"Y"`)
raster axis from its coordinate variable's CF attributes. This is the first, self-contained slice of
the planned `AxisResolver` engine; the larger spatial/time axis-resolution cluster
(`_detect_spatial_axes` and friends) and the other engines (geostationary handling, MDIM read,
netCDF writer) remain on `NetCDFBase` pending a dedicated extraction follow-up.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from osgeo import gdal

from pyramids.base._axes import X_AXIS_NAMES_ORDERED, Y_AXIS_NAMES_ORDERED
from pyramids.base._grid import cell_step
from pyramids.netcdf._mdim import _coordinate_values, open_mdarray
from pyramids.netcdf.cf import detect_axis, write_attributes_to_md_array
from pyramids.netcdf.utils import read_cf_attributes

_ROLE_OF_TYPE = {gdal.DIM_TYPE_HORIZONTAL_X: "X", gdal.DIM_TYPE_HORIZONTAL_Y: "Y"}

# What GDAL's netCDF driver writes on an axis of the map, as it writes the CRS of a variable.
_DRIVER_ATTRIBUTES = ("standard_name", "long_name", "units")


def labels_of_kept_cells(axis: gdal.Dimension, placed: np.ndarray) -> np.ndarray:
    """The labels that an axis has for the cells of a result, when the result has all of them.

    A result places its cells with one step. The rows of a Gaussian grid are not equally far apart,
    so the labels of the file say better where they are (#2172). A part of the rows is left as it
    is placed: the step of their own labels is a little different, and the part would no longer be
    on the grid of a raster that is cut to the same cells.

    Args:
        axis: The rows or the columns of the source.
        placed: The centres of the rows or the columns of the result.

    Returns:
        np.ndarray: The labels of `axis`, in the order of `placed`, or `placed` itself when it says
        the same or is another grid.
    """
    values, inverted = _coordinate_values(axis.GetIndexingVariable())
    result = placed
    if values is not None and not inverted and values.shape == placed.shape:
        labels = values.astype("float64")
        if (labels[0] > labels[-1]) != (placed[0] > placed[-1]):
            labels = labels[::-1]
        if same_cells(evenly_spaced(labels), placed) and not same_cells(labels, placed):
            result = labels.copy()
    return result


def evenly_spaced(labels: np.ndarray) -> np.ndarray:
    """Where one step puts the cells of an axis, which is what a geotransform says of them.

    Args:
        labels: The coordinate of each cell.

    Returns:
        np.ndarray: As many coordinates, which start at the same one.

    Examples:
        - The ends stay, and the one between moves:
            ```python
            >>> import numpy as np
            >>> evenly_spaced(np.array([40.0, 31.0, 20.0])).tolist()
            [40.0, 30.0, 20.0]

            ```
    """
    step = cell_step(labels) if labels.size > 1 else 0.0
    return np.asarray(labels[0] + np.arange(labels.size) * step)


def same_cells(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether two lists of coordinates are those of the same cells, but for rounding.

    Args:
        one: The coordinates of some cells.
        other: As many others.

    Returns:
        bool: `True` when none differs by more than a millionth of its value and of a cell. The
        first part is for float32, whose rounding grows with the value.

    Examples:
        - Rounding makes no other cells, and half a cell does:
            ```python
            >>> import numpy as np
            >>> centres = np.array([0.1, 0.2, 0.3])
            >>> same_cells(centres, centres.astype("float32"))
            True
            >>> same_cells(centres, centres + 0.05)
            False

            ```
    """
    cell = float(np.abs(np.diff(one)).max()) if one.size > 1 else 1.0
    return bool(np.allclose(one, other, rtol=1e-6, atol=cell * 1e-6, equal_nan=True))


def axis_role_of_dimension(dim: Any) -> str | None:
    """Classify a dimension as `"X"` (longitude) or `"Y"` (latitude) from its coordinate CF attributes.

    Reads the CF attributes of the dimension's coordinate (indexing) variable — `axis` (`X`/`Y`),
    `standard_name` (`longitude`/`latitude`), or `units` (`degrees_east`/`degrees_north`) — and
    classifies them through the shared `pyramids.netcdf.cf.detect_axis` heuristic. Returns `None` when
    the role cannot be determined.

    Args:
        dim: A GDAL MDArray dimension whose indexing variable carries the CF attributes.

    Returns:
        `"X"`, `"Y"`, or `None`.
    """
    indexing_var = dim.GetIndexingVariable()
    return None if indexing_var is None else _role(read_cf_attributes(indexing_var))


def _role(attributes: Mapping[str, Any]) -> str | None:
    """The map axis that a coordinate's attributes make it: `"X"`, `"Y"` or `None`.

    Attributes only: the empty `name` disables the name-pattern fallback, so that the attribute
    and the dimension-name stages stay separated. `detect_axis` can also answer `"T"` and `"Z"`,
    which are no axis of the map.
    """
    role = detect_axis("", dict(attributes))
    return role if role in ("X", "Y") else None


def names_a_map_axis(name: str) -> str | None:
    """The map axis that a dimension's name stands for: `"X"`, `"Y"` or `None`.

    Examples:
        - The case does not matter, and a name that is no map axis gives `None`:
            ```python
            >>> from pyramids.netcdf._axis import names_a_map_axis
            >>> [names_a_map_axis(name) for name in ("Lat", "x", "level")]
            ['Y', 'X', None]

            ```
    """
    role = detect_axis(name, {})
    return role if role in ("X", "Y") else None


def free_raster_names(taken: Collection[str]) -> tuple[str, str]:
    """The `(row, column)` names of a raster: `y` and `x`, unless a band dimension has one.

    A name that is taken gives way to the next one that a reader knows for the same axis.

    Args:
        taken: The names of the band dimensions.

    Returns:
        tuple[str, str]: The names.

    Examples:
        - The rows are called `yc` beside a band dimension `y`:
            ```python
            >>> from pyramids.netcdf._axis import free_raster_names
            >>> free_raster_names(["time"]), free_raster_names(["y"])
            (('y', 'x'), ('yc', 'x'))

            ```
    """
    return (
        next(name for name in Y_AXIS_NAMES_ORDERED if name not in taken),
        next(name for name in X_AXIS_NAMES_ORDERED if name not in taken),
    )


def map_axes(
    coordinates: Iterable[Mapping[str, Any] | None],
) -> tuple[int | None, int | None]:
    """Which dimensions are the columns and the rows, from the attributes of their coordinates.

    The last dimension that says so with the `axis` attribute is taken, and the first one that is
    an axis by its other attributes when none does. A band dimension called `lat` has the standard
    name `latitude` in a file that GDAL wrote, beside the rows with `axis: Y`. In a store where
    `lat` is the rows of another variable it has `axis: Y` too, and comes before the rows.

    Args:
        coordinates: The CF attributes of each dimension's coordinate, in storage order. `None`
            for a dimension that has no coordinate.

    Returns:
        tuple[int | None, int | None]: The `(x, y)` indices, each `None` when no dimension is
        that axis.

    Examples:
        - The dimension with `axis` is taken before the one that has only a standard name:
            ```python
            >>> from pyramids.netcdf._axis import map_axes
            >>> band, rows = {"standard_name": "latitude"}, {"axis": "Y"}
            >>> map_axes([band, rows, {"axis": "X"}])
            (2, 1)
            >>> map_axes([band, None, {"axis": "X"}])
            (2, 0)
            >>> map_axes([rows, rows, {"axis": "X"}])
            (2, 1)

            ```
    """
    found: dict[str, tuple[int, bool]] = {}
    for index, attributes in enumerate(coordinates):
        role = _role(attributes or {})
        stated = any(str(key).lower() == "axis" for key in attributes or {})
        if role and (role not in found or stated):
            found[role] = (index, stated)
    x_index, y_index = (found[role][0] if role in found else None for role in "XY")
    return x_index, y_index


def detect_axis_indices(dims: Any) -> tuple[int | None, int | None]:
    """Indices of the X (longitude) and Y (latitude) dimensions via CF coordinate attributes.

    Reads `axis`, `standard_name` and `units` of each dimension's coordinate (indexing) variable;
    :func:`map_axes` says which dimension is taken when two could be one axis.

    Args:
        dims: The MDArray's dimensions, in storage order.

    Returns:
        `(x_index, y_index)`, each `None` when the axis is not detected.
    """
    coordinates = [dim.GetIndexingVariable() for dim in dims]
    return map_axes(
        None if one is None else read_cf_attributes(one) for one in coordinates
    )


def _rows_and_columns(dims: Sequence[gdal.Dimension]) -> set[str]:
    """The names of an array's rows and columns, by their attributes or by their GDAL type.

    Args:
        dims: The dimensions of the array.

    Returns:
        set[str]: The two names; none for an array that has not both.
    """
    typed = [_ROLE_OF_TYPE.get(one.GetType()) for one in dims]
    grid = [
        typed.index(axis) if index is None and axis in typed else index
        for axis, index in zip("XY", detect_axis_indices(dims))
    ]
    return (
        set()
        if None in grid
        else {dims[index].GetName() for index in grid if index is not None}
    )


def band_axes_named_like_the_map(group: gdal.Group) -> set[str]:
    """Band dimensions of a store that have the name of a map axis, such as `lat` beside rows `y`.

    A dimension counts when a variable with rows and columns, by their attributes or by their
    GDAL type, has it beside them, and no such variable has it for its rows or columns. A store
    on `(time, lat, lon)` has none.

    Args:
        group: The group whose arrays are looked at.

    Returns:
        set[str]: The names of the dimensions.
    """
    roles = Counter(
        _ROLE_OF_TYPE.get(one.GetType()) or names_a_map_axis(one.GetName())
        for one in group.GetDimensions() or []
    )
    bands: set[str] = set()
    axes: set[str] = set()
    # Most stores have one dimension for each axis, and their arrays need not be opened.
    if max(roles["X"], roles["Y"]) > 1:
        for name in group.GetMDArrayNames() or []:
            array = open_mdarray(group, name)
            dims = array.GetDimensions() if array is not None else []
            grid = _rows_and_columns(dims)
            if grid:
                names = {one.GetName() for one in dims}
                bands |= {name for name in names if names_a_map_axis(name)}
                axes |= grid
    return bands - axes


def band_axes_by_name(shapes: Iterable[Sequence[str]]) -> set[str]:
    """Band dimensions with the name of a map axis, in a store that is known by its names only.

    Of the dimensions of a variable that have the name of one axis, the last is that axis. The
    others are band dimensions, unless they are the rows or the columns of another variable that
    has both.

    Args:
        shapes: The dimension names of each variable, in storage order.

    Returns:
        set[str]: The names of the dimensions.

    Examples:
        - `lat` is a band dimension beside the rows `y`, also when another variable has it alone:
            ```python
            >>> from pyramids.netcdf._axis import band_axes_by_name
            >>> band_axes_by_name([("lat", "y", "x"), ("lat",)])
            {'lat'}
            >>> band_axes_by_name([("lat", "y", "x"), ("t", "lat", "lon")])
            set()

            ```
    """
    bands: set[str] = set()
    axes: set[str] = set()
    for names in shapes:
        roles = {name: names_a_map_axis(name) for name in names}
        last = {role: name for name, role in roles.items() if role}
        bands |= {name for name, role in roles.items() if role and name != last[role]}
        if len(last) == 2:
            axes |= set(last.values())
    return bands - axes


def coordinate_attributes(
    group: gdal.Group, names: Iterable[str]
) -> dict[str, dict[str, Any]]:
    """The CF attributes of the coordinates of some dimensions; an empty dictionary for none."""
    arrays = {name: open_mdarray(group, name) for name in names}
    return {
        name: {} if array is None else dict(read_cf_attributes(array))
        for name, array in arrays.items()
    }


def band_axis_attributes(group: gdal.Group | None) -> dict[str, dict[str, Any]]:
    """What the band dimensions of a store that have the name of a map axis say about themselves.

    Args:
        group: The root group of the store, or `None`.

    Returns:
        dict[str, dict[str, Any]]: The CF attributes of each dimension's coordinate, to give to
        :func:`restore_coordinate_attributes` once GDAL has copied the store.
    """
    names = set() if group is None else band_axes_named_like_the_map(group)
    return coordinate_attributes(group, names) if names else {}


def add_coordinate_attributes(
    group: gdal.Group, attributes: Mapping[str, Mapping[str, Any]]
) -> None:
    """Give the rows and the columns of a rebuilt store what they said about themselves before.

    A store writes the attributes of `y`, `lat` and the like by the name. Under another name, such
    as `yc` or `rlat`, the coordinate would say nothing of what it is.

    Args:
        group: The group of the new store.
        attributes: The attributes that each coordinate had. One that the new store has by itself
            stays as it is.
    """
    for name in attributes.keys() & set(group.GetMDArrayNames()):
        array, had = group.OpenMDArray(name), attributes[name]
        has = read_cf_attributes(array)
        wanted = ("axis", *_DRIVER_ATTRIBUTES)
        lost = {key: had[key] for key in wanted if key in had and key not in has}
        write_attributes_to_md_array(array, lost)


def restore_coordinate_attributes(
    group: gdal.Group, attributes: Mapping[str, Mapping[str, Any]]
) -> None:
    """Take off what GDAL's netCDF driver wrote on a band dimension that it took for a map axis.

    The driver gives a dimension called `lat` the standard name `latitude`, and the like for
    `lon`, `x` and `y`, as it writes the CRS of a variable.

    Args:
        group: The group of the file, open for writing.
        attributes: What the coordinate of each such dimension should say, from
            :func:`band_axis_attributes`.
    """
    for name, wanted in attributes.items():
        array = open_mdarray(group, name)
        if array is None:
            continue
        written = read_cf_attributes(array)
        # What the store has itself is as it was: the driver writes no attribute that is there.
        added = [key for key in _DRIVER_ATTRIBUTES if key in written.keys() - wanted]
        for key in added:
            if key == "units":
                array.SetUnit("")
            else:
                array.DeleteAttribute(key)
