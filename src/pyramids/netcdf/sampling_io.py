"""CF chapter 9 ``timeSeries`` read and write for a SamplingDataset (issue #1758).

The data model lives in :mod:`pyramids.feature.series`, because a set of named sampling geometries
carrying a series is not NetCDF-specific. This module is one **serialization** of it: one data
model, several formats, each living with its own format.

Written to the CF **specification**, not to any one producer's files. All four of chapter 9's
``timeSeries`` layouts are supported:

===================  ====================================================  =======================
CF layout            On disk                                               In memory
===================  ====================================================  =======================
orthogonal           ``time(time)``, data ``(station, time)``              1-D shared axis
incomplete           ``time(station, time)``, data ``(station, time)``      2-D per-station axis
contiguous ragged    data ``(obs)`` + ``row_size(station)``                 flat + ``counts``
indexed ragged       data ``(obs)`` + ``station_index(obs)``                flat + ``counts``
===================  ====================================================  =======================

The two ragged forms are two encodings of one thing, so both read into the same in-memory shape --
flat values plus CSR counts -- and :func:`read_cf_timeseries` does not tell the caller which it
found. :func:`sniff_timeseries_layout` does, for a caller that needs to know.

Writing goes through GDAL's multidimensional API, as the rest of this package does; there is no
netCDF4 or xarray dependency on this path.

**Validation limit, stated rather than implied.** No CF ``timeSeries`` file produced by other
software is available in this repository, so the reader is verified against the specification and
against this module's own writer. It is *not* verified against third-party output, and a real file
may well exercise spellings these functions do not yet accept.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from osgeo import gdal
from pyproj import CRS

from pyramids.base.crs import VERTICAL_STANDARD_NAMES
from pyramids.feature.collection import FeatureCollection
from pyramids.feature.series import (
    STATION,
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
)
from pyramids.netcdf._mdim import open_mdarray
from pyramids.netcdf.cf import (
    build_coordinate_attrs,
    write_attributes_to_md_array,
    write_global_attributes,
)
from pyramids.netcdf.utils import _read_attributes

#: The global attribute CF keys a discrete-sampling file on. A reader checks this first, because
#: without it the file is not a DSG at all and any structure read out of it would be invented.
FEATURE_TYPE = "timeSeries"

#: The ``cf_role`` CF gives the instance (station) identifier variable.
TIMESERIES_ID = "timeseries_id"

#: Layout names this module reports. The two ragged forms are distinguished here, even though they
#: read into one in-memory shape, because a caller inspecting a file may need to know which it is.
ORTHOGONAL = "orthogonal"
INCOMPLETE = "incomplete"
CONTIGUOUS_RAGGED = "contiguous_ragged"
INDEXED_RAGGED = "indexed_ragged"

_STATION_DIM = "station"
#: Accepted spellings of the horizontal coordinate variables, in preference order. The writer
#: picks by CRS; the reader accepts either so a file from other software still loads.
_X_NAMES = ("lon", "x")
_Y_NAMES = ("lat", "y")
_CRS_VAR = "crs"
_TIME_DIM = "time"
_OBS_DIM = "obs"
_NAME_VAR = "station_name"
_ROW_SIZE_VAR = "row_size"
_INDEX_VAR = "station_index"
_STRING_LEN = 64

_ = VERTICAL_STANDARD_NAMES


def _string_type() -> gdal.ExtendedDataType:
    """The GDAL extended type for a variable-length string array.

    Returns:
        gdal.ExtendedDataType: The string type.
    """
    return gdal.ExtendedDataType.CreateString(_STRING_LEN)


def _float_type() -> gdal.ExtendedDataType:
    """The GDAL extended type for a float64 array.

    Returns:
        gdal.ExtendedDataType: The float64 type.
    """
    return gdal.ExtendedDataType.Create(gdal.GDT_Float64)


def _int_type() -> gdal.ExtendedDataType:
    """The GDAL extended type for an int32 array.

    Returns:
        gdal.ExtendedDataType: The int32 type.
    """
    return gdal.ExtendedDataType.Create(gdal.GDT_Int32)


def _write_values(array: gdal.MDArray, values: np.ndarray) -> None:
    """Write a numpy array into a GDAL MDArray.

    Args:
        array: The target array.
        values: The values, already shaped to the array's dimensions.
    """
    array.Write(np.ascontiguousarray(values))


def write_cf_timeseries(
    dataset: SamplingDataset, path: str, ragged_form: str = "contiguous"
) -> str:
    """Write a :class:`~pyramids.feature.series.SamplingDataset` as a CF ``timeSeries`` file.

    The on-disk layout follows the dataset's own axis: a shared axis writes CF's orthogonal
    multidimensional layout, a per-station axis writes the incomplete one, and a ragged axis writes
    one of the two ragged forms, selected by ``ragged_form``.

    The dataset's ``global_attributes`` are written with their types: text, numbers and lists of
    numbers. A ``bool`` is written as 1 or 0, because netCDF has no such type. ``featureType`` is
    the writer's own and is always ``timeSeries``.

    Args:
        dataset: The dataset to write. Must carry point stations -- see *Raises*.
        path: Destination path.
        ragged_form: Which ragged encoding to use when the axis is ragged -- ``"contiguous"``
            (per-station row counts) or ``"indexed"`` (a per-observation station index). Ignored
            for a rectangular axis.

    Returns:
        str: ``path``, for chaining.

    Warns:
        UserWarning: The dataset carries cross-sections. CF ``timeSeries`` has no encoding for a
            quantity integrated across a polyline, so every cross-section variable is **dropped**
            and the stations are written alone. The warning names what was dropped, because the
            motivating case -- a model history file -- routinely carries both, and losing half the
            file silently is worse than losing it loudly. Writing both kinds needs a second
            featureType in one file, which is a separate piece of work.

    Raises:
        ValueError: The dataset has no stations. CF ``timeSeries`` describes measurements at
            **points**; writing a cross-section's vertices as a station would claim a measurement
            at a point that was never measured, so this refuses rather than degrading the
            geometry. Also raised for an unknown ``ragged_form``, and when a **station** variable
            carries more than one vertical level -- CF ``timeSeries`` has no level dimension, and
            a series of profiles is the separate ``timeSeriesProfile`` featureType this writer
            does not implement. A **single** level is written normally, so
            ``dataset.isel(layer=[i])`` is a real way to write one. Ragged depth has no single
            level to select and is refused outright. A vertical coordinate that no station
            variable uses is not refused: nothing written depends on it.

    Examples:
        - Write a shared-axis dataset and read it straight back:
            ```python
            >>> import os, tempfile
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> from pyramids.netcdf.sampling_io import write_cf_timeseries, read_cf_timeseries
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(3, 2), units="m",
            ...     _data=np.array([[0.0, 100.0], [1.0, 101.0], [2.0, 102.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(3.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> path = os.path.join(tempfile.mkdtemp(), "gauges.nc")
            >>> _ = write_cf_timeseries(dataset, path)
            >>> back = read_cf_timeseries(path)
            >>> back.station_names
            ['gauge_a', 'gauge_b']
            >>> back["waterlevel"].data[:, 1].tolist()
            [100.0, 101.0, 102.0]

            ```
        - A ragged axis writes CF's contiguous form, and each run reads back at its own offsets:
            ```python
            >>> import os, tempfile
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> from pyramids.netcdf.sampling_io import write_cf_timeseries, read_cf_timeseries
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
            >>> gauges["name"] = ["short", "long"]
            >>> flat = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(5,), _data=np.arange(5.0)
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": flat},
            ...     axis=SeriesAxis(values=np.arange(5.0), counts=np.array([2, 3])),
            ...     crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> path = os.path.join(tempfile.mkdtemp(), "ragged.nc")
            >>> _ = write_cf_timeseries(dataset, path)
            >>> read_cf_timeseries(path).series_for("long", "waterlevel").tolist()
            [2.0, 3.0, 4.0]

            ```
    """
    if dataset.stations is None:
        raise ValueError(
            "CF timeSeries describes measurements at point stations, and this dataset has none. "
            "A cross-section is a polyline whose value is integrated across it, and a zone is an "
            "area whose value is an aggregate over it; writing either one's geometry as stations "
            "would claim measurements at points that were never measured."
        )
    if ragged_form not in ("contiguous", "indexed"):
        raise ValueError(
            f"ragged_form must be 'contiguous' or 'indexed', got {ragged_form!r}."
        )
    _refuse_vertical(dataset)
    _warn_dropped_sections(dataset)
    handle = gdal.GetDriverByName("netCDF").CreateMultiDimensional(path)
    group = handle.GetRootGroup()
    # `featureType` last, so the dataset's own attributes cannot replace it: a reader keys on it.
    write_global_attributes(
        group, {**dataset.global_attributes, "featureType": FEATURE_TYPE}
    )
    station_dim = _write_instances(group, dataset)
    axis = dataset.series_axis
    if axis.layout == "ragged":
        _write_ragged(group, dataset, station_dim, ragged_form)
    else:
        _write_rectangular(group, dataset, station_dim)
    handle.FlushCache()
    return path


def _refuse_vertical(dataset: SamplingDataset) -> None:
    """Refuse a dataset with a vertical dimension, by name rather than by stack trace.

    CF encodes a series of profiles as ``featureType = timeSeriesProfile``, which is a different
    layout from ``timeSeries`` -- it needs its own level dimension and, for ragged depth, a second
    set of offsets. That encoding is not implemented here.

    Without this guard the dataset reached ``MDArray.Write`` and GDAL raised
    ``RuntimeError: Illegal numpy array rank 3`` from inside a public pyramids function, naming
    nothing a caller could act on (M7).

    Args:
        dataset: The dataset about to be written.

    Raises:
        ValueError: A **station** variable carries a vertical dimension -- either more than two
            dimensions against a uniform coordinate, or any dimensions at all under ragged depth,
            which folds the layers into the variable's last axis.
    """
    # Scoped to what the writer will actually WRITE. Cross-section variables are dropped by
    # `_warn_dropped_sections` and never reach a file, so refusing because one of them is 3-D
    # blames a variable that was not going to be there either way (R2-M4). A `layer_coordinate`
    # that no station variable uses is likewise not a reason to refuse: nothing written depends
    # on it.
    stations = {
        name: variable
        for name, variable in dataset.variables.items()
        if variable.location == STATION
    }
    # `> 1` not `> 2`: a trailing layer extent of ONE is a single level, which CF timeSeries can
    # hold perfectly well -- it is an ordinary station series that happens to carry a depth label.
    # Refusing it made `isel(layer=[0])`, which this very message prescribes, impossible to
    # follow (R2-M3). The writers squeeze that axis before writing.
    deep = sorted(
        name
        for name, var in stations.items()
        if len(var.shape) > 2 and int(var.shape[2]) > 1
    )
    # Ragged depth keeps a station variable 2-D -- `(n_step, total_layers)` -- so a shape test
    # alone cannot see it; the layering itself is what makes those columns depths.
    ragged_deep = dataset.ragged_layers is not None and bool(stations)
    if not deep and not ragged_deep:
        return
    reason = (
        f"station variables {deep} have a vertical dimension"
        if deep
        else "this dataset's station variables carry ragged depth"
    )
    remedy = (
        "Select a single level (`dataset.isel(layer=[0])`) and write that"
        if deep
        else "Ragged depth has no single level to select, because each location has its own "
        "number of layers; read profiles with `profile_for(name, variable)` instead"
    )
    raise ValueError(
        f"{reason}, and CF timeSeries has no level dimension. A series of profiles is CF's "
        f"`timeSeriesProfile` featureType, a different layout with its own level dimension, "
        f"which this writer does not implement. {remedy}, or keep the dataset in memory."
    )


def _warn_dropped_sections(dataset: SamplingDataset) -> None:
    """Warn that cross-section variables will not be in the file.

    The drop itself is deliberate and tested -- refusing the whole file would make a mixed history
    file unwritable -- but it was undocumented and silent, and the motivating case carries both
    kinds (M6). No behaviour changes here beyond the warning.

    Args:
        dataset: The dataset about to be written.
    """
    # Every non-station kind, not just cross-sections. Scoping this to one kind is what made a
    # `zone` variable vanish in silence the moment a third kind existed -- the same defect M6
    # fixed for cross-sections, reintroduced by widening the vocabulary.
    # Derived from LOCATIONS, not listed. This warning only READS its dict, so unlike the
    # indexed dicts elsewhere a missing kind would not raise -- `present` would simply come out
    # empty, the function would return early, and that kind's variables would be dropped in
    # silence. That is exactly the defect M6 fixed for cross-sections, and listing the kinds by
    # hand is what would reintroduce it the moment a fourth exists.
    present = {
        kind: count
        for kind, count in dataset.location_counts.items()
        if kind != STATION and count
    }
    if not present:
        return
    dropped = sorted(
        name
        for name, variable in dataset.variables.items()
        if variable.location != STATION
    )
    listed = ", ".join(f"{count} {kind}(s)" for kind, count in present.items())
    warnings.warn(
        f"CF timeSeries describes measurements at points, so this file will contain the "
        f"{dataset.n_station} station(s) only; the {listed} and their variables {dropped} are "
        f"not written. Reading this file back gives a station-only dataset.",
        UserWarning,
        stacklevel=3,
    )


def _write_instances(group: gdal.Group, dataset: SamplingDataset) -> gdal.Dimension:
    """Write the station dimension, its identifier variable and its coordinates.

    The identifier carries ``cf_role = "timeseries_id"``, which is what makes the file a CF
    ``timeSeries`` collection rather than an unlabelled table.

    Args:
        group: The root group.
        dataset: The dataset being written.

    Returns:
        gdal.Dimension: The station dimension, returned rather than looked up again later.
        ``group.GetDimensions()[0]`` happened to work but relies on creation order, which is not
        part of GDAL's contract.
    """
    stations = dataset.stations
    if (
        stations is None
    ):  # pragma: no cover - write_cf_timeseries refuses this before we get here
        raise ValueError(
            "a CF timeSeries file needs point stations, and this dataset has none."
        )
    station_dim = group.CreateDimension(_STATION_DIM, None, None, dataset.n_station)
    names = group.CreateMDArray(_NAME_VAR, [station_dim], _string_type())
    write_attributes_to_md_array(
        names, {"cf_role": TIMESERIES_ID, "long_name": "station name"}
    )
    names.Write(list(dataset.station_names))
    geographic = _is_geographic(dataset.crs_wkt)
    # The coordinate NAMES follow the CRS, because `lon`/`lat` holding metres is the defect this
    # replaced: an external reader saw `standard_name = longitude` on values of 3.3e5 and placed
    # the stations outside the valid longitude range (M3). Attributes come from the shared CF
    # helper rather than being hard-coded, which is also what makes the no-CRS case write only the
    # axis role instead of asserting degrees.
    x_name, y_name = _coordinate_names(geographic)
    for var_name, values in (
        (x_name, np.asarray(stations.geometry.x, dtype="float64")),
        (y_name, np.asarray(stations.geometry.y, dtype="float64")),
    ):
        array = group.CreateMDArray(var_name, [station_dim], _float_type())
        attrs = build_coordinate_attrs(var_name, geographic)
        # `units` must go through SetUnit, not the attribute dict: GDAL's netCDF driver treats it
        # as the array's unit and silently drops an attribute of that name, so the writer looked
        # like it emitted CF coordinate units and emitted none (M4). Same workaround the data
        # variables already use below.
        units = attrs.pop("units", None)
        write_attributes_to_md_array(array, attrs)
        if units is not None:
            array.SetUnit(units)
        _write_values(array, values)
    if dataset.crs_wkt is not None:
        reference = group.CreateMDArray(_CRS_VAR, [], _int_type())
        write_attributes_to_md_array(reference, {"crs_wkt": dataset.crs_wkt})
    return station_dim


def _coordinate_names(geographic: bool | None) -> tuple[str, str]:
    """The names the horizontal coordinate arrays take, for a given CRS kind.

    The single source of truth for those names. ``_write_instances`` creates the arrays with them
    and ``_write_attrs`` points each data variable's ``coordinates`` attribute at them, so the two
    cannot disagree -- which is exactly what happened when the arrays were renamed for a projected
    CRS and the attribute kept naming ``lat lon`` (R2-M1).

    Args:
        geographic: ``True`` geographic, ``False`` projected, ``None`` no CRS.

    Returns:
        tuple[str, str]: The x-like and y-like array names, in that order.
    """
    return ("lon", "lat") if geographic is not False else ("x", "y")


def _cf_time_values(values: Any) -> tuple[np.ndarray, str | None]:
    """Axis values as a numeric CF time, with the ``units`` that make them meaningful.

    CF stores time as a NUMBER plus a reference (``"seconds since 1970-01-01"``), never as a
    date string. A `DatasetCollection` read from dated file names carries real timestamps, so
    its extracted axis is a ``<U10`` string array -- and writing that failed outright with
    ``ValueError: could not convert string to float``. Only the unlabelled positional fallback
    was writable, which meant the more informative axis was the one that could not be saved.

    Args:
        values: The axis values -- numeric, datetime-like, or date strings.

    Returns:
        tuple[numpy.ndarray, str | None]: The values as ``float64``, and the CF ``units`` string
        when they were converted from dates. ``None`` units means the values were already
        numeric and carry no reference of their own -- the same as before, since a band index or
        a bare step number is not a time.
    """
    array = np.asarray(values)
    if array.dtype.kind in "fiu":
        return array.astype("float64"), None
    # `datetime64[s]` explicitly, NOT `view("int64") / 1e9`. The view's unit is whatever pandas
    # chose -- measured as microseconds here, so dividing by 1e9 put 1979-01-01 at 283996.8
    # instead of 283996800 and every date decoded back as 1970-01-04. Casting to seconds makes
    # the unit part of the expression instead of an assumption about it.
    stamps = pd.to_datetime(array.ravel())
    seconds = stamps.to_numpy(dtype="datetime64[s]").astype("int64")
    return (
        np.asarray(seconds, dtype="float64").reshape(array.shape),
        "seconds since 1970-01-01 00:00:00",
    )


def _is_geographic(crs_wkt: str | None) -> bool | None:
    """Whether a WKT names a geographic CRS.

    Args:
        crs_wkt: The dataset's CRS as WKT, or ``None``.

    Returns:
        bool | None: ``True`` for geographic, ``False`` for projected, and ``None`` when there is
        no CRS -- which :func:`~pyramids.netcdf.cf.build_coordinate_attrs` renders as the axis
        role alone, rather than claiming degrees the data has not earned.
    """
    geographic: bool | None = None
    if crs_wkt is not None:
        geographic = bool(CRS.from_wkt(crs_wkt).is_geographic)
    return geographic


def _write_rectangular(
    group: gdal.Group, dataset: SamplingDataset, station_dim: gdal.Dimension
) -> None:
    """Write the orthogonal or incomplete layout.

    CF orders the data ``(station, time)``; this model holds ``(time, station)``, so the values are
    transposed on the way out and back again on the way in.

    Args:
        group: The root group.
        dataset: The dataset being written.
        station_dim: The station dimension, passed in rather than looked up.
    """
    geographic = _is_geographic(dataset.crs_wkt)
    axis = dataset.series_axis
    values, time_units = _cf_time_values(axis.values)
    n_step = values.shape[-1] if values.ndim == 2 else values.shape[0]
    if values.ndim == 2:
        # The dimension must NOT share the array's name here. CF writes `time(station, time)`,
        # but GDAL's multidim model binds an array named after a dimension to that dimension's
        # 1-D indexing variable, so writing a 2-D block into it fails with "Index exceeds
        # dimension bound". Naming the dimension separately avoids the collision; a CF reader
        # keys on `standard_name`, not on the dimension's spelling.
        time_dim = group.CreateDimension(f"{_TIME_DIM}_index", None, None, int(n_step))
        time_array = group.CreateMDArray(
            axis.name, [station_dim, time_dim], _float_type()
        )
        _write_values(time_array, values)
    else:
        time_dim = group.CreateDimension(_TIME_DIM, None, None, int(n_step))
        time_array = group.CreateMDArray(axis.name, [time_dim], _float_type())
        _write_values(time_array, values)
    write_attributes_to_md_array(time_array, {"standard_name": "time"})
    if time_units is not None:
        time_array.SetUnit(time_units)
    for name, variable in dataset.variables.items():
        if variable.location != "station":
            continue
        array = group.CreateMDArray(name, [station_dim, time_dim], _float_type())
        _write_values(array, _flatten_single_level(np.asarray(variable.data)).T)
        _write_attrs(array, variable, geographic)


def _write_ragged(
    group: gdal.Group,
    dataset: SamplingDataset,
    station_dim: gdal.Dimension,
    ragged_form: str,
) -> None:
    """Write one of the two ragged layouts.

    Contiguous ties each observation to a station by per-station row counts; indexed by a
    per-observation station index. Both encode the same thing.

    Args:
        group: The root group.
        dataset: The dataset being written.
        station_dim: The station dimension, passed in rather than looked up.
        ragged_form: ``"contiguous"`` or ``"indexed"``.
    """
    geographic = _is_geographic(dataset.crs_wkt)
    axis = dataset.series_axis
    counts = np.asarray(axis.counts, dtype="int32")
    values, time_units = _cf_time_values(axis.values)
    obs_dim = group.CreateDimension(_OBS_DIM, None, None, int(values.shape[0]))
    time_array = group.CreateMDArray(axis.name, [obs_dim], _float_type())
    write_attributes_to_md_array(time_array, {"standard_name": "time"})
    if time_units is not None:
        time_array.SetUnit(time_units)
    _write_values(time_array, values)
    if ragged_form == "contiguous":
        row_size = group.CreateMDArray(_ROW_SIZE_VAR, [station_dim], _int_type())
        write_attributes_to_md_array(row_size, {"sample_dimension": _OBS_DIM})
        _write_values(row_size, counts)
    else:
        index = group.CreateMDArray(_INDEX_VAR, [obs_dim], _int_type())
        write_attributes_to_md_array(index, {"instance_dimension": _STATION_DIM})
        _write_values(
            index, np.repeat(np.arange(counts.shape[0], dtype="int32"), counts)
        )
    for name, variable in dataset.variables.items():
        # Unreachable, and kept deliberately. A ragged axis describes a specific list of
        # locations, so the constructor refuses one alongside BOTH groups ("one per-location axis
        # cannot describe two independent groups") -- which means a ragged dataset can never carry
        # a cross-section variable to skip. The filter mirrors the rectangular writer's and would
        # be needed again the moment that invariant is relaxed, so it stays rather than becoming a
        # silent mis-write later.
        if variable.location != STATION:  # pragma: no cover - see above
            continue
        array = group.CreateMDArray(name, [obs_dim], _float_type())
        _write_values(array, np.asarray(variable.data, dtype="float64"))
        _write_attrs(array, variable, geographic)


def _flatten_single_level(values: np.ndarray) -> np.ndarray:
    """Drop a trailing layer axis of length one.

    A ``(n_step, n_location, 1)`` array is a single level, which CF ``timeSeries`` holds as an
    ordinary station series. Keeping the third axis would hand GDAL a rank-3 array and raise
    ``Illegal numpy array rank 3``, which is why ``isel(layer=[0])`` -- the remedy the vertical
    refusal prescribes -- could not actually be followed (R2-M3).

    Args:
        values: The variable's values.

    Returns:
        numpy.ndarray: ``values`` with a trailing length-1 axis removed, or unchanged when there
        is none. A layer axis longer than one is left alone: the refusal upstream stops it.
    """
    flattened = values
    if values.ndim == 3 and values.shape[2] == 1:
        flattened = values[:, :, 0]
    return flattened


def _write_attrs(
    array: gdal.MDArray, variable: SamplingVariable, geographic: bool | None
) -> None:
    """Write a variable's CF metadata.

    Args:
        array: The target array.
        variable: The variable whose metadata to write.
        geographic: The CRS kind, which decides what the coordinate arrays are called. Passed in
            rather than assumed: a projected file holds ``x``/``y``, and a ``coordinates``
            attribute naming ``lat``/``lon`` would point at arrays the file does not contain.
    """
    x_name, y_name = _coordinate_names(geographic)
    attrs: dict[str, Any] = {"coordinates": f"{y_name} {x_name} {_NAME_VAR}"}
    if variable.standard_name is not None:
        attrs["standard_name"] = variable.standard_name
    write_attributes_to_md_array(array, attrs)
    if variable.units is not None:
        # `units` must go through SetUnit, not the attribute dict: GDAL's netCDF driver treats it
        # as the array's unit and silently drops an attribute of that name, so a round trip loses
        # it. Measured -- standard_name survived as an attribute while units came back None.
        array.SetUnit(variable.units)


def _attr(obj: Any, name: str) -> Any:
    """An attribute's value, or ``None`` when it is absent.

    ``GetAttribute`` **raises** for a missing attribute rather than returning ``None`` -- the same
    shape as ``OpenMDArray``, and the reason this wrapper exists. Every caller here asks about
    attributes that are legitimately optional, so a raise would make the absence of metadata an
    error instead of a fact.

    Args:
        obj: A GDAL group or MDArray.
        name: The attribute name.

    Returns:
        Any: The value as a string, or ``None`` when the attribute is not present.
    """
    value = None
    if name in {attribute.GetName() for attribute in obj.GetAttributes()}:
        value = obj.GetAttribute(name).ReadAsString()
    return value


def sniff_timeseries_layout(path: str) -> str:
    """Which CF ``timeSeries`` layout a file is in, read off the file.

    Derived from the file's own structure rather than passed in, so a caller cannot assert a layout
    the arrays contradict. ``row_size`` with a ``sample_dimension`` means contiguous ragged; a
    ``station_index`` with an ``instance_dimension`` means indexed ragged; otherwise the time
    variable's rank distinguishes orthogonal from incomplete.

    Args:
        path: The file to inspect.

    Returns:
        str: ``"orthogonal"``, ``"incomplete"``, ``"contiguous_ragged"`` or ``"indexed_ragged"``.

    Raises:
        ValueError: The file cannot be opened as a multidimensional dataset, or it carries no
            ``featureType = "timeSeries"``. Reading a plain NetCDF as a DSG would invent structure
            that is not there.

    Examples:
        - A shared-axis file reports the orthogonal layout:
            ```python
            >>> import os, tempfile
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> from pyramids.netcdf.sampling_io import sniff_timeseries_layout, write_cf_timeseries
            >>> gauges = FeatureCollection.from_xyz([3.0], [51.0], crs=4326)
            >>> gauges["name"] = ["gauge_a"]
            >>> level = SamplingVariable(
            ...     name="level", location="station", shape=(3, 1), _data=np.zeros((3, 1))
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"level": level},
            ...     axis=SeriesAxis(values=np.arange(3.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> path = os.path.join(tempfile.mkdtemp(), "orth.nc")
            >>> _ = write_cf_timeseries(dataset, path)
            >>> sniff_timeseries_layout(path)
            'orthogonal'

            ```
        - The same data written in the indexed-ragged form reports that instead:
            ```python
            >>> import os, tempfile
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> from pyramids.netcdf.sampling_io import sniff_timeseries_layout, write_cf_timeseries
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
            >>> gauges["name"] = ["a", "b"]
            >>> flat = SamplingVariable(
            ...     name="level", location="station", shape=(5,), _data=np.arange(5.0)
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"level": flat},
            ...     axis=SeriesAxis(values=np.arange(5.0), counts=np.array([2, 3])),
            ...     crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> path = os.path.join(tempfile.mkdtemp(), "ir.nc")
            >>> _ = write_cf_timeseries(dataset, path, ragged_form="indexed")
            >>> sniff_timeseries_layout(path)
            'indexed_ragged'

            ```
    """
    try:
        handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
    except RuntimeError as error:
        # GDAL raises here rather than returning None when exceptions are enabled, so a file that
        # is not a NetCDF at all would surface as a RuntimeError from deep inside GDAL instead of
        # this module's own refusal.
        raise ValueError(
            f"cannot open {path!r} as a multidimensional dataset: {error}"
        ) from error
    if handle is None:
        raise ValueError(f"cannot open {path!r} as a multidimensional dataset.")
    group = handle.GetRootGroup()
    declared = _attr(group, "featureType")
    if declared != FEATURE_TYPE:
        raise ValueError(
            f"{path!r} declares featureType={declared!r}, not {FEATURE_TYPE!r}; it is not a CF "
            f"timeSeries file, and reading it as one would invent structure that is not there."
        )
    names = set(group.GetMDArrayNames())
    if _ROW_SIZE_VAR in names and _attr(
        group.OpenMDArray(_ROW_SIZE_VAR), "sample_dimension"
    ):
        layout = CONTIGUOUS_RAGGED
    elif _INDEX_VAR in names and _attr(
        group.OpenMDArray(_INDEX_VAR), "instance_dimension"
    ):
        layout = INDEXED_RAGGED
    else:
        time_name = _time_variable_name(group)
        layout = (
            INCOMPLETE
            if len(group.OpenMDArray(time_name).GetDimensions()) == 2
            else ORTHOGONAL
        )
    return layout


def _time_variable_name(group: gdal.Group) -> str:
    """The name of the axis (time) variable.

    Args:
        group: The root group.

    Returns:
        str: The variable name.

    Raises:
        ValueError: No variable declares ``standard_name = "time"``.
    """
    for name in group.GetMDArrayNames():
        if _attr(group.OpenMDArray(name), "standard_name") == "time":
            return str(name)
    raise ValueError(
        "no variable in this file declares standard_name='time', so its series axis cannot be "
        "identified."
    )


def read_cf_timeseries(path: str) -> SamplingDataset:
    """Read a CF ``timeSeries`` file into a :class:`~pyramids.feature.series.SamplingDataset`.

    The layout is sniffed, not supplied. Both ragged encodings read into the same in-memory shape
    -- flat values plus CSR counts -- because they are two encodings of one thing; use
    :func:`sniff_timeseries_layout` if you need to know which the file used.

    Args:
        path: The file to read.

    Returns:
        SamplingDataset: The dataset, with station names, coordinates, CRS, units, the axis and
        the file's global attributes. Those include ``Conventions`` and ``featureType``.

    Raises:
        ValueError: The file is not a CF ``timeSeries`` file, or its axis variable is missing.

    Examples:
        - Metadata survives the round trip, not just the numbers:
            ```python
            >>> import os, tempfile
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> from pyramids.netcdf.sampling_io import read_cf_timeseries, write_cf_timeseries
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
            >>> gauges["name"] = ["a", "b"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(2, 2), units="m",
            ...     standard_name="sea_surface_height", _data=np.zeros((2, 2)),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(2.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> path = os.path.join(tempfile.mkdtemp(), "meta.nc")
            >>> _ = write_cf_timeseries(dataset, path)
            >>> back = read_cf_timeseries(path)
            >>> back["waterlevel"].units, back["waterlevel"].standard_name
            ('m', 'sea_surface_height')
            >>> back.epsg
            4326

            ```
        - Both ragged encodings land in one in-memory shape, so the counts match either way:
            ```python
            >>> import os, tempfile
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> from pyramids.netcdf.sampling_io import read_cf_timeseries, write_cf_timeseries
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
            >>> gauges["name"] = ["a", "b"]
            >>> flat = SamplingVariable(
            ...     name="level", location="station", shape=(5,), _data=np.arange(5.0)
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"level": flat},
            ...     axis=SeriesAxis(values=np.arange(5.0), counts=np.array([2, 3])),
            ...     crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> folder = tempfile.mkdtemp()
            >>> _ = write_cf_timeseries(dataset, os.path.join(folder, "c.nc"))
            >>> _ = write_cf_timeseries(dataset, os.path.join(folder, "i.nc"), ragged_form="indexed")
            >>> first = read_cf_timeseries(os.path.join(folder, "c.nc"))
            >>> second = read_cf_timeseries(os.path.join(folder, "i.nc"))
            >>> first.series_axis.counts.tolist() == second.series_axis.counts.tolist()
            True

            ```
    """
    layout = sniff_timeseries_layout(path)
    handle = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
    group = handle.GetRootGroup()
    stations = _read_stations(group)
    time_name = _time_variable_name(group)
    time_array = group.OpenMDArray(time_name)
    time_values = np.asarray(time_array.ReadAsArray())
    # The dimension the observations run along, taken from the time variable itself rather than
    # assumed to be called "time" or "obs". Anything that does not span it is per-instance
    # metadata (CF's `z` is the usual one), not a series.
    time_dims = [dimension.GetName() for dimension in time_array.GetDimensions()]
    obs_dim = time_dims[-1] if time_dims else None
    skip = {
        _identifier_name(group),
        *_X_NAMES,
        *_Y_NAMES,
        _CRS_VAR,
        time_name,
        _ROW_SIZE_VAR,
        _INDEX_VAR,
    }
    if layout in (CONTIGUOUS_RAGGED, INDEXED_RAGGED):
        counts = _read_counts(group, layout, int(time_values.shape[0]), len(stations))
        axis = SeriesAxis(values=time_values, name=time_name, counts=counts)
        variables = _read_variables(group, skip, transpose=False, obs_dim=obs_dim)
    else:
        axis = SeriesAxis(values=time_values, name=time_name)
        variables = _read_variables(group, skip, transpose=True, obs_dim=obs_dim)
    crs_wkt = _read_crs(group)
    return SamplingDataset(
        stations=stations,
        cross_sections=None,
        variables=variables,
        axis=axis,
        crs_wkt=crs_wkt,
        file_name=path,
        global_attributes=_read_attributes(group),
    )


def _read_counts(
    group: gdal.Group, layout: str, n_obs: int, n_station: int
) -> np.ndarray:
    """Per-station observation counts, from whichever ragged encoding the file used.

    Args:
        group: The root group.
        layout: The sniffed layout.
        n_obs: Total observations, for the indexed form's bincount length check.
        n_station: Station count, so a station with no observations still gets a zero.

    Returns:
        numpy.ndarray: One count per station.
    """
    if layout == CONTIGUOUS_RAGGED:
        counts = np.asarray(
            group.OpenMDArray(_ROW_SIZE_VAR).ReadAsArray(), dtype="int64"
        )
    else:
        index = np.asarray(group.OpenMDArray(_INDEX_VAR).ReadAsArray(), dtype="int64")
        counts = np.bincount(index, minlength=n_station).astype("int64")
        _ = n_obs
    return counts


def _read_crs(group: gdal.Group) -> str | None:
    """The dataset CRS as WKT, from the scalar ``crs`` variable.

    It must be **opened by name**, not looked for in ``GetMDArrayNames()``. A scalar MDArray has no
    dimensions and GDAL does not list it there, so the membership test this used to do was always
    false and the CRS was silently dropped -- a dataset written in EPSG:3857 read back as 4326,
    because :func:`_read_stations` falls back to 4326 when nothing is found. The round-trip test
    did not catch it because its fixture *was* 4326.

    :func:`pyramids.netcdf._mdim.open_mdarray` is used rather than ``OpenMDArray``, which raises
    for a missing array instead of returning ``None``.

    Args:
        group: The root group.

    Returns:
        str | None: The WKT, or ``None`` when the file declares no CRS.
    """
    array = open_mdarray(group, "crs")
    return None if array is None else _attr(array, "crs_wkt")


def _open_coordinate(group: gdal.Group, names: tuple[str, ...]) -> Any:
    """Read the first of ``names`` the group actually holds.

    Args:
        group: The root group.
        names: Candidate array names, in preference order.

    Returns:
        Any: The array's values.

    Raises:
        ValueError: None of the names is present, which means the file carries no station
            coordinates and there is nothing to place the stations at.
    """
    available = set(group.GetMDArrayNames())
    found = next((name for name in names if name in available), None)
    if found is None:
        raise ValueError(
            f"this file has none of the station coordinate arrays {list(names)}; a CF timeSeries "
            f"collection needs coordinates to place its stations at. Present: "
            f"{sorted(available)}."
        )
    return group.OpenMDArray(found).ReadAsArray()


def _read_identifier(array: gdal.MDArray) -> list[str]:
    """The station identifiers from the ``cf_role`` array, whatever its type.

    Two GDAL/CF facts make this more than a one-liner, and both were found against a real NCEI
    template file rather than against our own output:

    - ``MDArray.Read()`` returns **raw bytes** for a numeric array -- a 1-element ``int32`` came
      back as a 4-byte ``bytearray``, which pandas then rejected with "Length of values (4) does
      not match length of index (1)". It only looked correct on our own files because *this*
      writer makes the identifier a string array, where ``Read()`` does return strings.
    - **CF does not require the identifier to be text.** A numeric station index is legal, and
      NCEI's template uses ``int32``. Those are stringified here so the dataset's
      ``name`` column is always text, which is what selection by name needs.

    Args:
        array: The identifier array.

    Returns:
        list[str]: One identifier per instance, as strings.
    """
    if array.GetDataType().GetClass() == gdal.GEDTC_STRING:
        return [str(value) for value in array.Read()]
    return [str(value) for value in np.asarray(array.ReadAsArray()).ravel().tolist()]


def _identifier_name(group: gdal.Group) -> str:
    """The name of the array carrying ``cf_role = "timeseries_id"``.

    CF ties the station identifier to its ``cf_role`` attribute and says **nothing** about what
    the array is called. This reader used to open ``station_name`` -- the name *this* writer gives
    it -- which worked on our own files and raised a raw GDAL
    ``RuntimeError: Array station_name does not exist`` on a valid third-party one. Found against
    an NCEI "gold standard" template, which calls the array ``timeSeries``.

    Args:
        group: The root group.

    Returns:
        str: The identifier array's name. Falls back to this writer's own spelling when no array
        declares the role, so a file that omits ``cf_role`` but follows our naming still reads.

    Raises:
        ValueError: No array declares the role and there is no conventionally-named one either,
            so there is nothing to name the stations from.
    """
    available = {str(name) for name in group.GetMDArrayNames()}
    for name in sorted(available):
        if _attr(group.OpenMDArray(name), "cf_role") == TIMESERIES_ID:
            return name
    if _NAME_VAR in available:
        return _NAME_VAR
    raise ValueError(
        f"no array in this file declares cf_role={TIMESERIES_ID!r}, and there is no "
        f"{_NAME_VAR!r} array either, so its stations cannot be identified. CF marks the station "
        f"identifier with that role; present arrays: {sorted(available)}."
    )


def _read_stations(group: gdal.Group) -> FeatureCollection:
    """The station group, from the identifier and coordinate variables.

    Args:
        group: The root group.

    Returns:
        FeatureCollection: Point features with a ``name`` column.
    """
    names = _read_identifier(group.OpenMDArray(_identifier_name(group)))
    # Both spellings, because the writer names them for the CRS -- `lon`/`lat` for a geographic
    # dataset, `x`/`y` for a projected one -- and a third-party file may use either.
    lon = np.asarray(_open_coordinate(group, ("lon", "x")), dtype="float64")
    lat = np.asarray(_open_coordinate(group, ("lat", "y")), dtype="float64")
    crs_wkt = _read_crs(group)
    collection = FeatureCollection.from_xyz(lon, lat, crs=crs_wkt or 4326)
    collection["name"] = [str(value) for value in names]
    return collection


def _read_variables(
    group: gdal.Group, skip: set[str], transpose: bool, obs_dim: str | None = None
) -> dict[str, SamplingVariable]:
    """The data variables, excluding the structural ones.

    A data variable is one that varies along the **observation** dimension. An array spanning
    only the instance dimension is per-station metadata, not a series -- CF's ``z`` is the common
    case, the station's own vertical position. Skipping by a fixed name list missed it: a real
    NCEI file carries ``z(timeSeries)``, which this read as a one-step variable and the dataset
    then refused with "variable 'z' has 1 steps but the 'time' axis has 10".

    Args:
        group: The root group.
        skip: Names that are structure, not data.
        transpose: ``True`` for a rectangular layout, where CF's ``(station, time)`` becomes this
            model's ``(time, station)``.
        obs_dim: The observation/time dimension's name. When given, any array that does not span
            it is treated as instance metadata and left out. ``None`` keeps the old
            name-list-only behaviour.

    Returns:
        dict[str, SamplingVariable]: The variables, by name.
    """
    variables: dict[str, SamplingVariable] = {}
    for name in group.GetMDArrayNames():
        if name in skip:
            continue
        array = group.OpenMDArray(name)
        if obs_dim is not None:
            spans = [dimension.GetName() for dimension in array.GetDimensions()]
            if obs_dim not in spans:
                continue
        values = np.asarray(array.ReadAsArray())
        if transpose and values.ndim == 2:
            values = values.T
        variables[name] = SamplingVariable(
            name=name,
            location="station",
            shape=tuple(int(size) for size in values.shape),
            units=array.GetUnit() or None,
            standard_name=_attr(array, "standard_name"),
            _data=values,
        )
    return variables
