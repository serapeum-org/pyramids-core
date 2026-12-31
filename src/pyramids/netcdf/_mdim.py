"""Shared low-level GDAL multidimensional (MDIM) helpers.

This module collects the small MDIM primitives that were previously duplicated across
``netcdf.py``, ``_lazy.py``, ``labeled.py`` and the ``ugrid`` subpackage: opening a root
group, opening an MDArray behind the ``RuntimeError``/``None`` guard, and reducing a
per-band NoData list to a scalar.

It also owns the **axis-orientation rule** (#705): whether a stored array must be reversed
along Y (south-to-north storage) and/or X (east-to-west storage) to reach GDAL's raster
convention of ``row 0 = north, col 0 = west``. The decision reads the coordinate variable
with its ``scale_factor``/``add_offset`` applied (:func:`scaled_axis_ascends`), never the
view's raw-derived geotransform, and includes the geostationary CRS detection
(:func:`dataset_is_geostationary`) its fallback needs. Every read path — the eager
``get_variable``, the chunked/dask ``read_array(chunks=)``, and the internal
``_read_variable`` — consumes the same rule, so they cannot disagree about which way up
the data is.

Keeping these in one place means a behavioural fix — e.g. a new GDAL guard — lands once
instead of in a dozen near-identical copies. The helpers are intentionally thin and
side-effect free; the heavier, workaround-coupled read paths (strided windowed reads and
the GDAL 3.13 ``AsClassicDataset`` materialisation) deliberately stay in ``netcdf.py``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from osgeo import gdal, osr

from pyramids.base._packing import (
    _is_identity_packing,
    apply_unpack,
)
from pyramids.base._stacklevel import _caller_stacklevel

#: PROJECTION attribute of the CF geostationary (GOES / Himawari / MTG) fixed-grid CRS.
GEOSTATIONARY_PROJECTION = "Geostationary_Satellite"


def root_group(ds: gdal.Dataset, *, required: bool = False) -> gdal.Group | None:
    """Return the MDIM root group of ``ds``.

    Args:
        ds: An open GDAL dataset.
        required: When ``True``, raise :class:`ValueError` if the dataset exposes no
            root group (i.e. it is not an MDIM NetCDF/HDF5/Zarr input) instead of
            returning ``None``.

    Returns:
        The :class:`osgeo.gdal.Group` root group, or ``None`` when the dataset has no
        multidimensional model and ``required`` is ``False``.

    Examples:
        - Fetch the root group of an opened multidim store:
            ```python
            >>> from osgeo import gdal  # doctest: +SKIP
            >>> ds = gdal.OpenEx("data.nc", gdal.OF_MULTIDIM_RASTER)  # doctest: +SKIP
            >>> rg = root_group(ds)  # doctest: +SKIP
            >>> sorted(rg.GetMDArrayNames())  # doctest: +SKIP
            ['lat', 'lon', 'tas']

            ```
        - A classic (non-MDIM) dataset yields ``None`` unless ``required``:
            ```python
            >>> from osgeo import gdal  # doctest: +SKIP
            >>> ds = gdal.Open("plain.tif")  # doctest: +SKIP
            >>> root_group(ds) is None  # doctest: +SKIP
            True

            ```
    """
    rg = ds.GetRootGroup()
    if rg is None and required:
        raise ValueError(
            "Dataset has no root group; multidimensional reads require MDIM "
            "(NetCDF/HDF5/Zarr) inputs."
        )
    return rg


def repeated_dimension(md_arr: gdal.MDArray | None) -> str | None:
    """The name that two of an array's dimensions share, or `None` when all differ.

    An averaging kernel or a covariance matrix has one: `(time, level, level)`. GDAL's netCDF
    driver ends the process when it reads a part of such an array through a classic view, so a
    caller that is about to hand one out has to know. The driver trips on the short name, so two
    dimensions of nested groups, `/level` and `/g/level`, count as a repeat too.

    Ask it about the array as stored. A view that reverses an axis renames the dimension, which
    hides the repeat and not the defect.

    Args:
        md_arr: The array as `open_mdarray` returns it, `None` included.

    Returns:
        str | None: The first name that comes back.

    Examples:
        - A kernel on two levels per time step repeats `level`:
            ```python
            >>> from osgeo import gdal
            >>> from pyramids.netcdf._mdim import repeated_dimension
            >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
            >>> root = store.GetRootGroup()
            >>> time = root.CreateDimension("time", None, None, 2)
            >>> level = root.CreateDimension("level", None, None, 4)
            >>> number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
            >>> kernel = root.CreateMDArray("kernel", [time, level, level], number)
            >>> repeated_dimension(kernel)
            'level'
            >>> profile = root.CreateMDArray("profile", [time, level], number)
            >>> print(repeated_dimension(profile))
            None

            ```
    """
    names = [] if md_arr is None else [dim.GetName() for dim in md_arr.GetDimensions()]
    return next((name for name in names if names.count(name) > 1), None)


def open_mdarray(rg: gdal.Group, name: str) -> gdal.MDArray | None:
    """Open an MDArray by name, returning ``None`` instead of raising.

    GDAL raises :class:`RuntimeError` (or returns ``None``) for a missing array; this
    folds both outcomes into a single ``None`` so callers can guard with a plain
    ``if md_arr is None``.

    Args:
        rg: The store's multidimensional root group.
        name: The MDArray (variable) name.

    Returns:
        The opened :class:`osgeo.gdal.MDArray`, or ``None`` when it cannot be opened.

    Examples:
        - Open a variable that exists:
            ```python
            >>> arr = open_mdarray(rg, "tas")  # doctest: +SKIP
            >>> arr.GetDimensionCount()  # doctest: +SKIP
            3

            ```
        - A missing variable returns ``None`` instead of raising:
            ```python
            >>> open_mdarray(rg, "does_not_exist") is None  # doctest: +SKIP
            True

            ```
    """
    group, _, leaf = name.rpartition("/")
    try:
        # A group-qualified name ("forecast/temperature") is what the variable
        # enumeration emits for a store that nests its variables, and
        # `OpenMDArray` resolves names only within the group it is called on.
        # Walking down to the owning group first is what makes every name the
        # enumeration hands out openable.
        for step in filter(None, group.split("/")):
            rg = rg.OpenGroup(step)
            if rg is None:
                return None
        return rg.OpenMDArray(leaf)
    except RuntimeError:
        return None


def home_of(group: gdal.Group, name: str) -> tuple[gdal.Group, str]:
    """The group that a variable belongs in and its name there, with the groups made on the way.

    The counterpart of :func:`open_mdarray` for a variable that is about to be created: netCDF
    allows no `/` in a name, so `sensor/w` is the variable `w` in the group `sensor`.

    Args:
        group: The writable group that the name is relative to.
        name: The name of the variable, with the path of its group.

    Returns:
        tuple[gdal.Group, str]: The group, and the last part of the name.

    Examples:
        - The groups of the path are there afterwards, and one that exists is used:

          ```python
          >>> from osgeo import gdal
          >>> from pyramids.netcdf._mdim import home_of
          >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
          >>> root = store.GetRootGroup()
          >>> home, leaf = home_of(root, "sensor/deep/w")
          >>> home.GetFullName(), leaf
          ('/sensor/deep', 'w')
          >>> home_of(root, "sensor/v")[0].GetGroupNames()
          ['deep']

          ```
        - A name without a path stays where it is:

          ```python
          >>> from osgeo import gdal
          >>> from pyramids.netcdf._mdim import home_of
          >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
          >>> home, leaf = home_of(store.GetRootGroup(), "v")
          >>> home.GetFullName(), leaf
          ('/', 'v')

          ```
    """
    path, _, leaf = name.rpartition("/")
    for step in filter(None, path.split("/")):
        known = step in (group.GetGroupNames() or [])
        group = group.OpenGroup(step) if known else group.CreateGroup(step)
    return group, leaf


def no_data_value_of(md_arr: gdal.MDArray) -> float | int | None:
    """The array's declared fill value, at the precision its type holds.

    GDAL's netCDF driver does **not** list `_FillValue` among an array's attributes, so it
    cannot be read from an attribute mapping -- it is reachable only through these dedicated
    accessors. A reader that looks for an `_FillValue` attribute finds nothing and silently
    treats every sentinel as ordinary data.

    `GetNoDataValueAsDouble` is exact for every type but the two 64-bit integer ones, where a
    double's 53-bit mantissa cannot hold the value: the common `-9223372036854775806` fill came
    back as `-9.223372036854776e+18`, which is not the declared fill -- as Python numbers the two
    compare unequal -- and which a NumPy comparison against the `int64` array matches too
    broadly, since it casts the array to `float64` as well: the fill *and* every neighbour that
    rounds to the same double compare equal. Those two types are read through their own
    accessors instead.

    Args:
        md_arr: The array whose fill value to read.

    Returns:
        float | int | None: The fill value -- an exact `int` for a 64-bit integer array, a
        `float` for any other numeric one -- or `None` when the array declares none, and for a
        string or compound array.
    """
    data_type = md_arr.GetDataType()
    numeric_type = (
        data_type.GetNumericDataType()
        if data_type.GetClass() == gdal.GEDTC_NUMERIC
        else None
    )
    if numeric_type == gdal.GDT_Int64:
        value: float | int | None = md_arr.GetNoDataValueAsInt64()
    elif numeric_type == gdal.GDT_UInt64:
        value = md_arr.GetNoDataValueAsUInt64()
    else:
        value = md_arr.GetNoDataValueAsDouble()
    return value


def is_packed(md_arr: gdal.MDArray) -> bool:
    """Whether the array stores counts that a `scale_factor` / `add_offset` turns into values.

    GDAL's netCDF driver keeps the two attributes out of the array's attribute list, so they
    are reachable only through `GetScale` / `GetOffset`.

    Args:
        md_arr: The array to ask.

    Returns:
        bool: `False` for an array that declares neither, or a pair that changes nothing.
    """
    return not _is_identity_packing(md_arr.GetScale(), md_arr.GetOffset())


def read_unpacked(md_arr: gdal.MDArray, **window: Any) -> np.typing.NDArray | None:
    """Read an array in physical units, a packed one's gaps as `NaN`.

    The sentinel of a packed array is a stored count, so scaling it with the rest would turn a
    gap into a value: `-999` with a scale of 0.1 and an offset of 10 reads as `-89.9`.

    Args:
        md_arr: The array to read.
        **window: `array_start_idx` / `count`, passed to `ReadAsArray` for a partial read.

    Returns:
        np.ndarray | None: The values as `float64` when the array is packed, and exactly as
            stored when it is not. `None` when the array has no readable values.
    """
    stored = md_arr.ReadAsArray(**window)
    result: np.typing.NDArray | None = stored
    if stored is not None and is_packed(md_arr):
        result = apply_unpack(stored, md_arr.GetScale(), md_arr.GetOffset())
        fill = no_data_value_of(md_arr)
        if fill is not None:
            result = np.where(stored == fill, np.nan, result)
    return result


def one_name_for_two(name: str) -> ValueError:
    """The error for two axes of one name that are not, or would not stay, one dimension.

    Args:
        name: The name they share.

    Returns:
        ValueError: The error, to be raised by the caller.
    """
    return ValueError(
        f"{name!r} names two axes. They can share that dimension only while they have the same "
        "length and the same coordinates, in the same order. To change one of them, read the "
        "values and build a variable with `from_array` that has a name for each axis."
    )


def require_same_steps(
    names: Sequence[str], dim: str, before: Sequence[Any], after: Sequence[Any]
) -> None:
    """Refuse to give one of two axes that share a dimension other steps than the second has.

    An operation along `dim` changes the first axis of that name. A file holds one list of
    coordinates per name, so the new ones would stand for the second axis too, and its cells would
    be saved under the wrong ones. A cut is let through: the two axes then differ in length, which
    is refused when a container is built.

    Args:
        names: The band dimensions of the result.
        dim: The dimension the operation ran along.
        before: The positions of its steps.
        after: The positions of those that the first axis has now.

    Raises:
        ValueError: `dim` names two axes, and the first has as many steps as before but others.
    """
    if list(names).count(dim) > 1 and len(before) == len(after):
        if list(before) != list(after):
            raise one_name_for_two(dim)


def scalar_no_data(no_data_value: Any) -> Any:
    """Reduce a per-band NoData list/tuple to its first (scalar) value.

    Scalars pass through unchanged; an empty list/tuple is returned as-is.

    Args:
        no_data_value: A scalar NoData value or a per-band sequence of them.

    Returns:
        The scalar NoData value (the first element of a non-empty sequence).

    Examples:
        - A per-band list collapses to its first value:
            ```python
            >>> scalar_no_data([-9999.0, -9999.0, -9999.0])
            -9999.0

            ```
        - A scalar passes straight through:
            ```python
            >>> scalar_no_data(0)
            0

            ```
        - An empty sequence is returned unchanged:
            ```python
            >>> scalar_no_data([])
            []

            ```
    """
    if isinstance(no_data_value, (list, tuple)) and no_data_value:
        return no_data_value[0]
    return no_data_value


def unflatten_band_axes(arr: Any, band_dim_names: Any, band_dim_sizes: Any) -> Any:
    """Undo GDAL's row-major flatten of a multi-band-dim read: ``(bands, rows, cols)`` back to
    ``(*band_dim_sizes, rows, cols)``.

    GDAL's classic raster view flattens every non-spatial dimension into one bands axis. When a
    variable has more than one band dimension, callers rebuild the separate axes with this reshape.
    It is a no-op for a 2-D array, a single band dimension, or missing sizes. One source for the
    reshape that the container fan-out, the reduce materialize path, and the variable writer each did
    inline (ARC-69).

    Args:
        arr: The read array, `(bands, rows, cols)` when flattened.
        band_dim_names: The variable's non-spatial dimension names.
        band_dim_sizes: The non-spatial dimension sizes in storage order.

    Returns:
        `arr` reshaped to `(*band_dim_sizes, rows, cols)` when it has more than one band dimension and
        is 3-D; otherwise `arr` unchanged.
    """
    if len(band_dim_names) > 1 and getattr(arr, "ndim", 0) == 3 and band_dim_sizes:
        arr = arr.reshape(*band_dim_sizes, arr.shape[-2], arr.shape[-1])
    return arr


def strip_netcdf_subdataset_prefix(path: str) -> str:
    """Return the bare file path from a GDAL ``NETCDF:"<path>":<var>`` subdataset spec.

    GDAL names a NetCDF subdataset as ``NETCDF:"C:\\data\\f.nc":temperature``; the quoted path can
    itself hold a colon (a Windows drive letter), so a naive ``split(":")`` mis-parses it. Parse the
    quoted remainder with ``rfind('"')`` and the rare unquoted ``NETCDF:<path>:<var>`` form with a
    right split. A path without the prefix is returned unchanged. Single source for the three call
    sites (`_is_file_backed`, the lazy read, and the interop read) that used to strip it inline (review L1).

    Args:
        path: A file path or a ``NETCDF:`` subdataset spec.

    Returns:
        str: The bare, reopenable file path.
    """
    if not path or not path.startswith("NETCDF:"):
        return path
    rest = path[len("NETCDF:") :]
    if rest.startswith('"'):
        closing = rest.rfind('"')
        return rest[1:closing] if closing > 0 else rest
    return rest.rsplit(":", 1)[0]


def attach_srs(md_arr: gdal.MDArray, srs: osr.SpatialReference) -> None:
    """Give an array its CRS, naming the dimensions its axes run along.

    GDAL reads the mapping of an array's CRS as dimension numbers: which dimension the first CRS
    axis runs along, then the second. A CRS attached as it comes is matched to dimensions 1 and
    2 in an order that means something else, so the axes came out swapped for some ranks and
    right for others, depending on whether the CRS puts northing or easting first (#1892).

    The y and x dimensions are the ones typed so, wherever they stand. An array that does not
    type both is taken to end in y, x, which is how every in-memory build lays one out.

    Args:
        md_arr: The array, edited in place.
        srs: The CRS. It is copied, so the caller's own mapping is left alone.
    """
    attached = srs.Clone()
    dims = md_arr.GetDimensions()
    if len(dims) >= 2:
        numbers = {dim.GetType(): number for number, dim in enumerate(dims, start=1)}
        y = numbers.get(gdal.DIM_TYPE_HORIZONTAL_Y)
        x = numbers.get(gdal.DIM_TYPE_HORIZONTAL_X)
        if y is None or x is None:
            y, x = len(dims) - 1, len(dims)
        # In this order an entry says which CRS axis x runs along, then y; a vertical axis, if
        # there is one, follows and has no dimension to name.
        attached.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        order = attached.GetDataAxisToSRSAxisMapping()
        along = [0] * len(order)
        along[order[0] - 1] = x
        along[order[1] - 1] = y
        attached.SetDataAxisToSRSAxisMapping(along)
    md_arr.SetSpatialRef(attached)


def dataset_is_geostationary(dataset: gdal.Dataset) -> bool:
    """Report whether ``dataset``'s CRS is the CF geostationary projection.

    Args:
        dataset: Any open GDAL dataset, including an ``AsClassicDataset`` view.

    Returns:
        ``True`` for a geostationary (GOES / Himawari / MTG) fixed-grid CRS.

    Examples:
        - A GOES granule's classic view reports the fixed-grid projection:
            ```python
            >>> dataset_is_geostationary(gdal.Open('NETCDF:"goes.nc":CMI'))  # doctest: +SKIP
            True

            ```
    """
    srs = dataset.GetSpatialRef() if dataset is not None else None
    return bool(
        srs is not None and srs.GetAttrValue("PROJECTION") == GEOSTATIONARY_PROJECTION
    )


def scaled_axis_ascends(dims: list, index: int) -> bool | None:
    """Report whether an axis' **scaled** coordinate increases, or ``None`` if it cannot be read.

    Mirrors GDAL's own classic netCDF driver rule (``frmts/netcdf/netcdfdataset.cpp``), which
    applies the coordinate variable's ``scale_factor``/``add_offset`` before deciding::

        yMinMax[i] = add_offset + yMinMax[i] * scale_factor
        bBottomUp  = (yMinMax[0] <= yMinMax[1])

    There ``yMinMax`` holds the axis' **first and last** values, so the rule is "the axis
    ascends". This applies the same scaling but demands **strict monotonicity** of the whole
    coordinate rather than comparing the endpoints: a constant axis (which GDAL's ``<=`` would
    call ascending), a non-monotonic axis (which a ``[::-1]`` reversal could not sort anyway),
    and any non-finite value are all reported as unknown — the geotransform sign is the better
    signal for those.

    An ``AsClassicDataset`` geotransform must **not** be used for this. GDAL derives it from the
    *raw* indexing-variable values (``GDALMDArray::GuessGeoTransform`` -> ``IsRegularlySpaced``),
    never from ``GetUnscaled()``. A coordinate packed with a **negative** ``scale_factor`` — the
    radian scan angles of a geostationary granule — therefore ascends in raw storage while the
    physical axis descends, so the sign is positive for an array that is already north-up.
    Trusting it mirrors the raster about its own geotransform (#705).

    Args:
        dims: The MDArray's dimensions, as returned by ``GetDimensions()``.
        index: Index of the axis' dimension within ``dims``.

    Returns:
        ``True``/``False`` when the scaled coordinate is **strictly monotonic** (every step
        increasing / every step decreasing); ``None`` when the dimension exposes no usable 1-D
        coordinate (curvilinear grids, mesh files, bare index dimensions), when any value is
        non-finite, or when the axis is non-monotonic, constant, or of size 1 — a ``[::-1]``
        reversal cannot sort a non-monotonic axis, so no direction is claimed for one. The caller
        then falls back to the geotransform sign.

    Examples:
        - A geostationary ``y`` packed with a negative ``scale_factor`` descends physically, even
          though its raw values ascend:
            ```python
            >>> scaled_axis_ascends(cmi.GetDimensions(), 0)  # doctest: +SKIP
            False

            ```
        - A dimension with no coordinate variable cannot say:
            ```python
            >>> scaled_axis_ascends(mesh.GetDimensions(), 0)  # doctest: +SKIP

            ```
    """
    result = None
    values, inverted = _coordinate_values(_indexing_variable(dims, index))
    if values is not None and values.ndim == 1 and values.size >= 2:
        # Endpoints alone would mis-decide a non-monotonic (malformed) coordinate, and the `[::-1]`
        # reversal built on the answer would not actually sort one. Demand strict monotonicity --
        # a NaN anywhere poisons the diffs into "neither", which also covers the fill-value-endpoint
        # case: `NaN < x` is False everywhere, so a naive endpoint comparison would silently call
        # the axis descending and mirror the raster. Report "unknown" and let the caller's
        # geotransform-sign fallback decide.
        steps = np.diff(values.astype("f8"))
        ascends_strictly = bool(np.all(steps > 0))
        descends_strictly = bool(np.all(steps < 0))
        if ascends_strictly or descends_strictly:
            result = ascends_strictly != inverted
    return result


def unordered_coordinates(group: gdal.Group | None, prefix: str = "") -> list[str]:
    """The dimensions whose coordinate neither rises nor falls all the way.

    CF requires that of a coordinate variable, which is a variable with the name of its only
    dimension.

    Args:
        group: The group to look at, with the groups below it, or `None` for a raster without one.
        prefix: The path of the group, put before the names.

    Returns:
        list[str]: Their names, with the path of a group below the first one.

    Examples:
        - A label given twice, and one that is out of order:

          ```python
          >>> import numpy as np
          >>> from osgeo import gdal
          >>> from pyramids.netcdf._mdim import unordered_coordinates
          >>> store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
          >>> root = store.GetRootGroup()
          >>> number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
          >>> for name, labels in (("a", [1, 1]), ("b", [3, 1, 2]), ("c", [3, 2, 1])):
          ...     dimension = root.CreateDimension(name, None, None, len(labels))
          ...     array = root.CreateMDArray(name, [dimension], number)
          ...     written = array.Write(np.array(labels, dtype="float64"))
          >>> unordered_coordinates(root)
          ['a', 'b']

          ```
    """
    found: list[str] = []
    if group is None:
        return found
    for name in group.GetMDArrayNames() or []:
        array = group.OpenMDArray(name)
        if (
            array is not None
            and [one.GetName() for one in array.GetDimensions()] == [name]
            and array.GetDataType().GetClass() == gdal.GEDTC_NUMERIC
            # GDAL refuses to read a coordinate without records, and an order takes two labels.
            and array.GetDimensions()[0].GetSize() > 1
            and not is_ordered(array.ReadAsArray())
        ):
            found.append(prefix + name)
    for name in group.GetGroupNames() or []:
        found += unordered_coordinates(group.OpenGroup(name), f"{prefix}{name}/")
    return found


def is_ordered(values: np.ndarray) -> bool:
    """Whether labels rise or fall all the way. Labels in words are not asked to.

    Neighbours are compared, and not subtracted: that would wrap around for unsigned numbers, and
    dates in nanoseconds are too large for a float.

    Args:
        values: The labels of one dimension.

    Returns:
        bool: `False` for one given twice, one out of order, or a missing one.
    """
    before, after = values[:-1], values[1:]
    return values.dtype.kind not in "iufM" or bool(
        np.all(after > before) or np.all(after < before)
    )


def warn_of_unordered(names: list[str]) -> None:
    """Say which dimensions of a file about to be written are not in order.

    Args:
        names: Their names. Without any, nothing is said.

    Warns:
        UserWarning: There are some. They are written nevertheless, for the caller may want that
            order.
    """
    if names:
        warnings.warn(
            f"the labels of {', '.join(map(repr, names))} neither rise nor fall all the way, as "
            "CF requires of the coordinate of a dimension. They are written as they are.",
            stacklevel=_caller_stacklevel(),
        )


def _indexing_variable(dims: list, index: int) -> gdal.MDArray | None:
    """The dimension's 1-D coordinate variable, or ``None`` when it has none GDAL can read."""
    try:
        indexing_var = dims[index].GetIndexingVariable()
    except (RuntimeError, AttributeError):
        indexing_var = None
    if indexing_var is not None and indexing_var.GetDimensionCount() != 1:
        indexing_var = None
    return indexing_var


def _coordinate_values(indexing_var: gdal.MDArray | None) -> tuple[Any, bool]:
    """Read a coordinate's scaled values, or its raw values plus a "reverse me" flag.

    ``GetUnscaled()`` is a zero-copy view applying ``scale_factor``/``add_offset``; it is a no-op
    (scale 1, offset 0) for an unpacked coordinate. When GDAL declines to build it, never silently
    compare the RAW values: a negative ``scale_factor`` -- exactly what a geostationary granule packs
    its scan angle with -- reverses the physical direction, which is the whole of #705. Read raw and
    report that its order is inverted.

    Returns:
        ``(values, inverted)``, where ``values`` is ``None`` when nothing could be read.
    """
    values = None
    inverted = False
    if indexing_var is not None:
        try:
            unscaled = indexing_var.GetUnscaled()
        except (RuntimeError, AttributeError):
            unscaled = None
        try:
            if unscaled is not None:
                values = np.asarray(unscaled.ReadAsArray())
            else:
                values = np.asarray(indexing_var.ReadAsArray())
                scale = indexing_var.GetScale()
                inverted = scale is not None and scale < 0
        except (RuntimeError, AttributeError, TypeError):
            values = None
    return values, inverted


def y_axis_is_bottom_up(dims: list, y_index: int, classic_view: gdal.Dataset) -> bool:
    """Report whether the Y axis runs south-to-north and must be reversed to north-up order.

    Falls back to the geotransform sign only when the Y dimension exposes no usable 1-D
    coordinate — there the raw geotransform is all GDAL has. That fallback is *unsafe for a
    geostationary axis*: GDAL builds the geotransform from the raw scan angles, which ascend
    under the negative ``scale_factor`` a granule packs them with, so the sign says "flip" for an
    array that is already north-up (#705). Since such a cube goes on to adopt the classic
    driver's north-up metre geotransform, never flip it on that signal alone.

    Residual limitation: the carve-out relies on :func:`dataset_is_geostationary` recognising the
    CRS. A granule whose ``grid_mapping`` is missing or non-standard **and** whose coordinate is
    unreadable leaves only the raw sign, which would re-mirror it — undecidable in principle, since
    with neither signal nothing identifies the file as geostationary. Real granules carry both.

    Args:
        dims: The MDArray's dimensions.
        y_index: Index of the Y dimension within ``dims``.
        classic_view: The ``AsClassicDataset`` view, used only for the fallback.

    Returns:
        ``True`` when the array must be reversed along Y.

    Examples:
        - A south-to-north latitude must be reversed:
            ```python
            >>> y_axis_is_bottom_up(tas.GetDimensions(), 0, view)  # doctest: +SKIP
            True

            ```
    """
    ascends = scaled_axis_ascends(dims, y_index)
    if ascends is None:
        geostationary = dataset_is_geostationary(classic_view)
        result = classic_view.GetGeoTransform()[5] > 0 and not geostationary
    else:
        result = ascends
    return result


def x_axis_is_right_to_left(
    dims: list, x_index: int, classic_view: gdal.Dataset
) -> bool:
    """Report whether the X axis runs east-to-west and must be reversed to west-to-east order.

    The exact mirror of :func:`y_axis_is_bottom_up`, applied to columns. GDAL's classic netCDF
    driver never flips X — it emits a negative ``gt[1]`` instead — but a negative pixel width
    leaks through pyramids' ``abs()``-based cell size and bbox arithmetic, so normalize the array
    to ``col 0 = west`` the same way rows are normalized to ``row 0 = north``.

    Args:
        dims: The MDArray's dimensions.
        x_index: Index of the X dimension within ``dims``.
        classic_view: The ``AsClassicDataset`` view, used only for the fallback.

    Returns:
        ``True`` when the array must be reversed along X.

    Examples:
        - A west-to-east longitude is already in raster order:
            ```python
            >>> x_axis_is_right_to_left(tas.GetDimensions(), 1, view)  # doctest: +SKIP
            False

            ```
    """
    ascends = scaled_axis_ascends(dims, x_index)
    if ascends is None:
        geostationary = dataset_is_geostationary(classic_view)
        result = classic_view.GetGeoTransform()[1] < 0 and not geostationary
    else:
        result = not ascends
    return result


def axis_flips(rg: gdal.Group, md_arr: gdal.MDArray) -> tuple[bool, bool]:
    """Return ``(needs_y_flip, needs_x_flip)`` for the array's **trailing** raster plane.

    Both flips are decided together — one ``AsClassicDataset`` build, one read of each coordinate —
    because every caller needs the pair. This returns the *trailing*-plane decision. The eager
    ``get_variable`` path resolves an explicit / CF-detected ``x_dim``/``y_dim`` via
    ``_resolve_spatial_dims`` and decides flips for *that* plane; the lazy ``read_array(chunks=)``
    path now threads the same resolved plane into ``build_lazy_array`` and uses this trailing
    decision only as the fallback when no plane was resolved (a 1-D coordinate read) (#728).
    ``_read_variable`` still normalizes the trailing two axes and carries no plane override. Its
    in-tree callers read coordinate/time variables (and, on the plot paths, named coordinate/data
    variables) whose spatial plane is trailing, so the trailing decision is correct for them; a
    *non-trailing*-plane data variable read through ``_read_variable`` would be normalized on the
    trailing plane, not its resolved one.

    Args:
        rg: The root group, kept alive to prevent SWIG garbage collection of the view.
        md_arr: The MDArray to probe.

    Returns:
        ``(needs_y_flip, needs_x_flip)``; ``(False, False)`` for a 1-D array or when the orientation
        cannot be probed.
    """
    dims = md_arr.GetDimensions()
    result = (False, False)
    if len(dims) >= 2:
        try:
            view = md_arr.AsClassicDataset(len(dims) - 1, len(dims) - 2, rg)
            result = (
                y_axis_is_bottom_up(dims, len(dims) - 2, view),
                x_axis_is_right_to_left(dims, len(dims) - 1, view),
            )
        except Exception:  # nosec B110 - driver/orientation probe is best-effort
            result = (False, False)
    return result


def needs_y_flip(rg: gdal.Group, md_arr: gdal.MDArray) -> bool:
    """Report whether an MDArray's Y dimension is stored south-to-north.

    Decides from the coordinate variable with its ``scale_factor``/``add_offset`` applied (see
    :func:`scaled_axis_ascends`), the same rule the eager ``get_variable`` read uses, so the two
    read paths cannot disagree about which way up the data is.

    Args:
        rg: The root group (passed through to ``AsClassicDataset`` and kept alive to
            prevent SWIG garbage collection of the view).
        md_arr: The MDArray to probe.

    Returns:
        ``True`` when the array has 2+ dimensions and is stored south-to-north;
        ``False`` for 1-D arrays or already north-up data.

    Examples:
        - A south-to-north 2-D grid needs flipping to a north-up raster:
            ```python
            >>> needs_y_flip(rg, rg.OpenMDArray("tas"))  # doctest: +SKIP
            True

            ```
        - A 1-D coordinate array never needs flipping:
            ```python
            >>> needs_y_flip(rg, rg.OpenMDArray("lat"))  # doctest: +SKIP
            False

            ```
    """
    return axis_flips(rg, md_arr)[0]


def needs_x_flip(rg: gdal.Group, md_arr: gdal.MDArray) -> bool:
    """Report whether an MDArray's X dimension is stored east-to-west.

    The column-wise mirror of :func:`needs_y_flip`. A descending longitude is legal CF but no
    known producer writes one; without this, a lazy read would return the columns mirrored with
    respect to the eager read of the same variable.

    Args:
        rg: The root group (kept alive to prevent SWIG garbage collection of the view).
        md_arr: The MDArray to probe.

    Returns:
        ``True`` when the array has 2+ dimensions and is stored east-to-west.

    Examples:
        - A west-to-east grid is already in raster order:
            ```python
            >>> needs_x_flip(rg, rg.OpenMDArray("tas"))  # doctest: +SKIP
            False

            ```
    """
    return axis_flips(rg, md_arr)[1]
