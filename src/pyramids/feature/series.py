"""Sampling geometries carrying a series of values (issue #1758).

A hydrodynamic or hydrological model writes two kinds of result. **Map** output -- a value
everywhere on the grid, per step -- already has homes in this package:
:class:`~pyramids.dataset.Dataset` for a raster, :class:`~pyramids.netcdf.ugrid.MeshDataset` for an
unstructured mesh. **History** output does not: it is a series at a handful of named monitoring
locations the modeller placed, with no grid at all.

This module is that home. :class:`SamplingDataset` holds the locations and
:class:`SamplingVariable` holds one quantity's table, with :class:`SeriesAxis` describing the axis
they run along.

Why it lives under :mod:`pyramids.feature` rather than with the mesh code: the shape is not
mesh-specific. A mesh driver is one producer of it, and the raster containers are others, so a type
several subpackages return must not sit inside one of them. ``feature`` is also the lowest of the
three at runtime -- it imports neither ``dataset`` nor ``netcdf`` -- so every producer can reach it
with a plain top-level import.

The two location kinds are modelled separately and deliberately:

- a **station** is a point, and its value is a *sample at a location* (a gauge's water level);
- a **cross-section** is a polyline, and its value is a quantity *integrated across the line*
  (discharge through a channel section).

Their counts are independent, so their value tables differ in length and one flat table cannot hold
both. Their semantics differ too, which is why interpolating between cross-sections, or rasterizing
them, is meaningless -- a flux through one section says nothing about a point between two of them.

Example:
    Three gauges and two cross-sections against one five-step axis:

        >>> import numpy as np
        >>> from pyramids.feature import FeatureCollection
        >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
        >>> gauges = FeatureCollection.from_xyz([0.0, 1.0, 2.0], [10.0, 11.0, 12.0], crs=4326)
        >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
        >>> level = SamplingVariable(
        ...     name="waterlevel",
        ...     location="station",
        ...     shape=(5, 3),
        ...     units="m",
        ...     _data=np.zeros((5, 3)),
        ... )
        >>> dataset = SamplingDataset(
        ...     stations=gauges,
        ...     cross_sections=None,
        ...     variables={"waterlevel": level},
        ...     axis=SeriesAxis(values=np.arange(5.0)),
        ... )
        >>> dataset.n_station, dataset.axis_name
        (3, 'time')
        >>> dataset.station_names
        ['gauge_a', 'gauge_b', 'gauge_c']
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS

from pyramids.base._bbox import Bbox
from pyramids.base.crs import stamp_crs
from pyramids.base.vertical import LayerCoordinate, RaggedLayers
from pyramids.feature.collection import FeatureCollection

#: The column every location group must carry. Selection by name is the capability this type exists
#: to provide -- a nodes-only mesh cannot do it -- so a group without names is refused rather than
#: allowed to fail later at the point of use.
NAME_COLUMN = "name"

#: Location kinds a variable may be defined on. A **closed** set, not an open vocabulary: each kind
#: carries its own geometry group and its own semantics (see the module docstring), so a new one is
#: a deliberate addition with those written down, never a string a caller invents.
STATION = "station"
CROSS_SECTION = "cross_section"

#: An area whose value is an aggregate OVER that area -- a catchment's mean rainfall. Distinct from
#: a station (a sample at a point) and a cross-section (a quantity integrated across a line),
#: because an area-aggregate is neither, and filing one under either would make that kind's
#: meaning untrue.
ZONE = "zone"
LOCATIONS = (STATION, CROSS_SECTION, ZONE)


#: The three storage modes a series axis can be in. CF chapter 9 defines four ``timeSeries``
#: layouts, but its contiguous-ragged and indexed-ragged forms collapse to one in-memory shape --
#: flat values plus CSR offsets -- so three modes cover all four.
ORTHOGONAL = "orthogonal"
INCOMPLETE = "incomplete"
RAGGED = "ragged"


@dataclass
class SeriesAxis:
    """The axis a :class:`SamplingVariable`'s values run along.

    Its own type rather than a bare array plus a name, so the axis can grow the per-location
    ragged forms CF defines without the dataset constructor sprouting three more parameters.

    ``name`` defaults to ``"time"`` because that is the common case, but the axis is **not**
    required to be time. A single :class:`~pyramids.dataset.Dataset` has no time at all -- its
    leading axis is bands -- so naming the parameter ``time`` would force a breaking rename the
    moment a raster becomes a producer.

    Three storage modes, covering all four of CF chapter 9's ``timeSeries`` layouts. The mode is
    **derived** from the arrays rather than declared, because a mode a caller passes can disagree
    with the arrays while one read off them cannot:

    ===========================  ==========================  =============  ====================
    ``layout``                   ``values``                  ``counts``     CF layout
    ===========================  ==========================  =============  ====================
    ``"orthogonal"``             1-D, shared                 ``None``       orthogonal multidim.
    ``"incomplete"``             2-D ``(n_location, n_step)``  ``None``       incomplete multidim.
    ``"ragged"``                 1-D flat, ``sum(counts)``     per-location   contiguous / indexed
    ===========================  ==========================  =============  ====================

    Attributes:
        values: The coordinate values.
        name: What the axis is, e.g. ``"time"`` or ``"band"``.
        counts: Per-location run lengths, making the axis ragged. ``None`` for a rectangular one.

    Example:
        >>> import numpy as np
        >>> from pyramids.feature.series import SeriesAxis
        >>> axis = SeriesAxis(values=np.arange(3.0))
        >>> axis.name, len(axis), axis.layout
        ('time', 3, 'orthogonal')
        >>> ragged = SeriesAxis(values=np.arange(10.0), counts=np.array([2, 5, 3]))
        >>> ragged.layout, ragged.offsets.tolist()
        ('ragged', [0, 2, 7, 10])
    """

    values: np.ndarray
    name: str = "time"
    counts: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Refuse arrays that describe no layout, or two at once.

        Checked here because every consumer downstream reads ``layout`` and trusts it; an axis
        that is internally inconsistent would make each of them wrong in a different way.

        Raises:
            ValueError: ``values`` is neither 1-D nor 2-D; or ``counts`` is given alongside a 2-D
                ``values`` (that names two layouts at once); or a count is negative, which makes
                the offsets non-monotonic and every later run wrong; or the counts do not sum to
                the number of values, which leaves values orphaned or reads past the end.
        """
        values = np.asarray(self.values)
        if values.ndim not in (1, 2):
            raise ValueError(
                f"a series axis must be 1-D or 2-D, got {values.ndim}-D with shape "
                f"{values.shape}; nothing in CF chapter 9 describes that."
            )
        if self.counts is None:
            return
        if values.ndim == 2:
            raise ValueError(
                "`counts` and a 2-D `values` describe both the ragged and the incomplete layout "
                "at once; pass flat values with counts, or 2-D values without them."
            )
        counts = np.asarray(self.counts)
        if (counts < 0).any():
            raise ValueError(
                f"negative run length in `counts`: {counts.tolist()}. The offsets would stop "
                f"being monotonic and every later run would read the wrong values."
            )
        if int(counts.sum()) != int(values.shape[0]):
            raise ValueError(
                f"`counts` sum to {int(counts.sum())} but there are {int(values.shape[0])} "
                f"values; some values would belong to no location, or a run would read past the "
                f"end."
            )

    @property
    def layout(self) -> str:
        """Which of the three storage modes this axis is in.

        Returns:
            str: ``"orthogonal"``, ``"incomplete"`` or ``"ragged"``.

        Examples:
            - A 1-D axis with no counts is shared by every location:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature.series import SeriesAxis
                >>> SeriesAxis(values=np.arange(5.0)).layout
                'orthogonal'

                ```
            - Counts make it ragged; a 2-D ``values`` makes it incomplete:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature.series import SeriesAxis
                >>> SeriesAxis(values=np.arange(10.0), counts=np.array([2, 5, 3])).layout
                'ragged'
                >>> SeriesAxis(values=np.zeros((3, 5))).layout
                'incomplete'

                ```
        """
        if self.counts is not None:
            mode = RAGGED
        else:
            mode = INCOMPLETE if np.asarray(self.values).ndim == 2 else ORTHOGONAL
        return mode

    @property
    def offsets(self) -> np.ndarray | None:
        """CSR offsets into the flat values, or ``None`` for a rectangular axis.

        Location ``j``'s run is ``values[offsets[j]:offsets[j + 1]]``. Offsets only mean something
        when runs differ in length, so they are absent otherwise.

        Returns:
            numpy.ndarray | None: ``n_location + 1`` offsets, starting at 0, or ``None``.

        Examples:
            - Location 1's run is ``values[2:7]``:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature.series import SeriesAxis
                >>> axis = SeriesAxis(values=np.arange(10.0), counts=np.array([2, 5, 3]))
                >>> axis.offsets.tolist()
                [0, 2, 7, 10]
                >>> axis.values[axis.offsets[1]:axis.offsets[2]].tolist()
                [2.0, 3.0, 4.0, 5.0, 6.0]

                ```
            - A rectangular axis has none, because its runs are all the same length:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature.series import SeriesAxis
                >>> SeriesAxis(values=np.arange(5.0)).offsets is None
                True

                ```
        """
        if self.counts is None:
            bounds = None
        else:
            counts = np.asarray(self.counts, dtype="int64")
            bounds = np.concatenate([[0], np.cumsum(counts)]).astype("int64")
        return bounds

    def require_offsets(self) -> np.ndarray:
        """The CSR offsets, for a caller that has established the axis is ragged.

        ``offsets`` is ``None`` for a rectangular axis, and every caller here reaches it only
        after checking :attr:`layout`. That guarantee lives in control flow, which a type checker
        cannot follow -- this puts it in the types and makes it a real runtime guarantee too, so
        it cannot rot into a ``NoneType`` subscript if a future caller skips the check.

        Returns:
            numpy.ndarray: The offsets.

        Raises:
            ValueError: The axis is not ragged, so it has no offsets.
        """
        bounds = self.offsets
        if bounds is None:
            raise ValueError(
                f"this {self.name!r} axis is {self.layout!r}, not ragged, so it has no CSR "
                f"offsets; its runs all have the same length."
            )
        return bounds

    @property
    def n_location(self) -> int | None:
        """How many locations this axis describes, or ``None`` when it is shared by all of them.

        Returns:
            int | None: The location count for a per-location layout, else ``None``.
        """
        if self.counts is not None:
            count = int(np.asarray(self.counts).shape[0])
        elif np.asarray(self.values).ndim == 2:
            count = int(np.asarray(self.values).shape[0])
        else:
            count = None
        return count

    def __len__(self) -> int:
        """Number of steps.

        For an orthogonal axis that is the shared step count; for an incomplete one the per-location
        step count; for a ragged one the **total** flat length, since runs differ and no single
        per-location figure exists.

        Returns:
            int: The step count, as described above.
        """
        values = np.asarray(self.values)
        return int(values.shape[-1]) if values.ndim == 2 else int(values.shape[0])


@dataclass
class SamplingVariable:
    """One quantity's values across every location, along the series axis.

    A sibling of :class:`~pyramids.netcdf.ugrid.MeshVariable`, deliberately **not** a reuse of it.
    ``MeshVariable.location`` is a bare :class:`str`, so a ``"station"`` value is not blocked --
    but 42 sites across 11 modules branch on ``location == "node" | "edge" | "face" | "volume"``,
    and a new value falls through every ``else`` arm. Those arms mean "not a mesh element, pass
    through untouched", which is silently correct in some and silently wrong in others, with
    nothing failing loudly.

    Attributes:
        name: Variable name, as the source file spells it.
        location: Which group this indexes -- one of `LOCATIONS`: ``"station"``,
            ``"cross_section"`` or ``"zone"``. Validated against `LOCATIONS`, so this list
            and the check cannot drift apart.
        shape: ``(n_axis, n_location)``, or ``(n_axis, n_location, n_layer)`` in 3-D.
        attributes: Verbatim attributes from the source.
        units: Physical units, e.g. ``"m"`` or ``"m3 s-1"``.
        standard_name: CF standard name, when the source declares one.
        nodata: Fill value marking a missing reading.
        dimensions: Source dimension names, in order.
        active: Optional validity mask, same shape as the data -- a gauge can go offline
            mid-record, which is not the same thing as a missing value. ``True`` means active.
        _data: Eagerly held values, or ``None`` when loading lazily.
        _loader: Callable returning the values on first access.
        _dtype: Declared dtype, so the type is known before any read.
        _source_path: File the values come from, for a deferred partial read.

    Example:
        >>> import numpy as np
        >>> from pyramids.feature.series import SamplingVariable
        >>> variable = SamplingVariable(
        ...     name="waterlevel", location="station", shape=(2, 1), _data=np.zeros((2, 1))
        ... )
        >>> variable.data.shape
        (2, 1)
    """

    name: str
    location: str
    shape: tuple[int, ...]
    attributes: dict[str, Any] = field(default_factory=dict)
    units: str | None = None
    standard_name: str | None = None
    nodata: float | None = None
    dimensions: tuple[str, ...] = field(default_factory=tuple)
    active: np.ndarray | None = None
    _data: np.ndarray | None = field(default=None, repr=False)
    _loader: Callable[[], np.ndarray] | None = field(default=None, repr=False)
    _dtype: np.dtype | None = field(default=None, repr=False)
    _source_path: str | None = field(default=None, repr=False)

    @property
    def data(self) -> np.typing.NDArray | None:
        """The values, triggering the lazy load on first access.

        Returns:
            numpy.ndarray | None: The values, or ``None`` when the variable carries neither data
            nor a loader.
        """
        if self._data is None and self._loader is not None:
            self._data = self._loader()
        return self._data

    @property
    def has_data_source(self) -> bool:
        """Whether the variable can produce values without reading anything now.

        Returns:
            bool: ``True`` when it holds data or a loader.
        """
        return self._data is not None or self._loader is not None


def _check_axis_locations(
    axis: SeriesAxis, sizes: dict[str, int], present: dict[str, bool]
) -> None:
    """Refuse an axis whose per-location structure cannot describe this dataset's groups.

    Args:
        axis: The shared series axis.
        sizes: Row count per location kind.
        present: Whether each location kind has a group.

    Raises:
        ValueError: The axis is per-location and the dataset carries both groups, or the axis's
            location count disagrees with the one group that is present.
    """
    declared = axis.n_location
    if declared is None:
        return
    kinds = [kind for kind in LOCATIONS if present[kind]]
    if len(kinds) != 1:
        raise ValueError(
            f"the {axis.name!r} axis is {axis.layout!r}, so it describes {declared} "
            f"specific locations -- but this dataset carries {kinds}. One per-location "
            f"axis cannot describe two independent groups, whose counts are unrelated; "
            f"give each group its own dataset, or use a shared (orthogonal) axis."
        )
    if declared != sizes[kinds[0]]:
        raise ValueError(
            f"the {axis.name!r} axis describes {declared} locations but the dataset has "
            f"{sizes[kinds[0]]} {kinds[0]}s; a location would be left with no series, or "
            f"a series with no location."
        )


def _check_variable_location(
    name: str, variable: SamplingVariable, present: dict[str, bool]
) -> None:
    """Refuse a variable whose ``location`` is unknown or absent from this dataset.

    Args:
        name: The variable's key.
        variable: The variable to check.
        present: Whether each location kind has a group.

    Raises:
        ValueError: The location is outside the closed set, or names a group that is absent.
    """
    if variable.location not in LOCATIONS:
        raise ValueError(
            f"variable {name!r} has location {variable.location!r}, which is not one of "
            f"{list(LOCATIONS)}. A new location kind is a deliberate addition, not a "
            f"string a caller supplies."
        )
    if not present[variable.location]:
        raise ValueError(
            f"variable {name!r} is located on {variable.location!r}, but the dataset has "
            f"no {variable.location!r} group, so it describes nothing."
        )


def _check_axis_extent(
    name: str, variable: SamplingVariable, axis: SeriesAxis, n_axis: int
) -> None:
    """Refuse a variable whose leading extent disagrees with the axis.

    Shared by the ragged-depth and rectangular paths, which both need it for the same reason and
    had two copies of it.

    Args:
        name: The variable's key.
        variable: The variable to check.
        axis: The shared series axis.
        n_axis: The axis's step count.

    Raises:
        ValueError: The leading extent is not ``n_axis``.
    """
    if variable.shape[0] != n_axis:
        raise ValueError(
            f"variable {name!r} has {variable.shape[0]} steps but the {axis.name!r} "
            f"axis has {n_axis}; every slice of it would be misaligned."
        )


def _check_variable_extents(
    name: str,
    variable: SamplingVariable,
    axis: SeriesAxis,
    expected: int,
    ragged_layers: RaggedLayers | None,
) -> None:
    """Refuse a variable whose extents do not match the dataset, per storage mode.

    Three modes, three sets of extents:

    - **ragged depth** folds the location dimension into the layer dimension, so the layer total
      is checked and the location count deliberately is not -- ``shape[1]`` is a layer total
      there, and reading it as a location count would refuse the normal case.
    - **ragged axis** folds locations into a flat observation dimension, so the rectangular
      extents do not apply at all and are replaced.
    - **rectangular** checks both the axis and the location extents.

    The axis extent is checked in all three, which is the part that was once skipped along with
    the location count.

    Args:
        name: The variable's key.
        variable: The variable to check.
        axis: The shared series axis.
        expected: The size of the variable's own location group.
        ragged_layers: The ragged vertical layering, or ``None``.

    Raises:
        ValueError: An extent disagrees with the dataset.
    """
    n_axis = len(axis)
    if ragged_layers is not None:
        total_layers = int(ragged_layers.offsets[-1])
        if variable.shape[-1] != total_layers:
            raise ValueError(
                f"variable {name!r} is {variable.shape[-1]} wide in its layer dimension "
                f"but `ragged_layers` totals {total_layers}; a location would read past "
                f"its own layers into the next one's."
            )
        _check_axis_extent(name, variable, axis, n_axis)
    elif axis.layout == RAGGED:
        _check_ragged_variable(name, variable, axis)
    else:
        _check_axis_extent(name, variable, axis, n_axis)
        if len(variable.shape) < 2 or variable.shape[1] != expected:
            raise ValueError(
                f"variable {name!r} covers "
                f"{variable.shape[1] if len(variable.shape) > 1 else 0} "
                f"{variable.location}s but the dataset has {expected}; the values would "
                f"be attributed to the wrong location."
            )


def _check_layer_extent(
    name: str, variable: SamplingVariable, layer_coordinate: LayerCoordinate | None
) -> None:
    """Refuse a 3-D variable whose layer extent disagrees with the uniform depths.

    Args:
        name: The variable's key.
        variable: The variable to check.
        layer_coordinate: The uniform vertical coordinate, or ``None``.

    Raises:
        ValueError: The layer extent is not the number of declared depths.
    """
    if layer_coordinate is None or len(variable.shape) <= 2:
        return
    n_layer = len(np.asarray(layer_coordinate.values))
    if variable.shape[2] != n_layer:
        raise ValueError(
            f"variable {name!r} has {variable.shape[2]} layers but "
            f"`layer_coordinate` describes {n_layer}; every value would be "
            f"attributed to the wrong depth."
        )


def _check_active_mask(name: str, variable: SamplingVariable) -> None:
    """Refuse an ``active`` mask whose shape has drifted from its data.

    Args:
        name: The variable's key.
        variable: The variable to check.

    Raises:
        ValueError: The mask's shape is not the data's shape.
    """
    if variable.active is None:
        return
    if tuple(variable.active.shape) != tuple(variable.shape):
        raise ValueError(
            f"variable {name!r} has an `active` mask of shape "
            f"{tuple(variable.active.shape)} but data of shape {tuple(variable.shape)}; "
            f"it would blank the wrong elements."
        )


def _check_ragged_variable(
    name: str, variable: SamplingVariable, axis: SeriesAxis
) -> None:
    """Refuse a flat variable that does not match the axis's CSR layout.

    The rectangular invariants do not apply to a ragged variable -- it has no ``(n_axis,
    n_location)`` shape at all -- so they are replaced rather than skipped.

    Only the flat length is checked here. A run-count-vs-location-count check also lived here
    until mutation testing showed it could not fail: a ragged axis is refused unless exactly one
    location group is present, and the dataset-level check in ``_check_variables`` then catches
    any count mismatch first. It was removed rather than left as a guard implying coverage it did
    not have.

    Args:
        name: The variable's name, for the message.
        variable: The variable to check.
        axis: The ragged axis.
        n_location: How many locations the variable's group holds, for the message.

    Raises:
        ValueError: The flat length does not equal ``offsets[-1]``, so some run would read past
            its end.
    """
    offsets = axis.require_offsets()
    total = int(offsets[-1])
    if variable.shape[0] != total:
        raise ValueError(
            f"variable {name!r} is ragged and holds {variable.shape[0]} values, but the "
            f"{axis.name!r} axis's runs total {total}; some run would read past its end."
        )


#: The statistics `ops/_zonal.zonal_stats` accepts, checked before a long read starts.
ZONAL_STATS = frozenset({"mean", "sum", "min", "max", "std", "var", "count"})


def series_location_kind(features: Any) -> tuple[str, str]:
    """Which location kind a feature set belongs to, from its geometry.

    Args:
        features: The locations offered to an ``extract_series`` / ``sample`` call.

    Returns:
        tuple[str, str]: The location kind and the geometry type it came from.

    Raises:
        ValueError: The features mix geometry kinds -- points read a pixel while polygons reduce
            over many, so one call cannot mean both -- or they are lines, which describe a
            cross-section whose flux this does not compute.
    """
    kinds = sorted({str(value) for value in features.geometry.geom_type})
    if len(kinds) != 1:
        raise ValueError(
            f"An extraction needs a single geometry kind, got {kinds}: points read the "
            f"containing pixel while polygons reduce over the pixels inside, so one call cannot "
            f"mean both. Split them and call it twice."
        )
    geometry = kinds[0]
    if geometry in ("Point", "MultiPoint"):
        return STATION, geometry
    if geometry in ("Polygon", "MultiPolygon"):
        return ZONE, geometry
    raise ValueError(
        f"An extraction reads at points or over polygons, and these features are {geometry!r}. "
        f"A line describes a {CROSS_SECTION!r}, whose value is a flux integrated across it -- "
        f"that is a different computation and this does not do it."
    )


def checked_reducer(reducer: str) -> str:
    """Validate a zonal statistic name before it reaches ``zonal_stats``.

    Checked here so a typo is refused by name rather than producing a ``KeyError`` from a missing
    column after every timestep has already been read.

    Args:
        reducer: The caller's statistic name.

    Returns:
        str: ``reducer``, unchanged, when it is one ``zonal_stats`` supports.

    Raises:
        ValueError: The name is not a supported statistic.
    """
    if reducer not in ZONAL_STATS:
        raise ValueError(
            f"reducer must be one of {sorted(ZONAL_STATS)}, got {reducer!r}."
        )
    return reducer


def _group_keyword(kind: str) -> str:
    """The constructor keyword that carries a given location kind's group.

    An explicit table rather than ``f"{kind}s"`` with a special case for ``cross_section``: the
    string arithmetic happened to work for the three current kinds and would break on the first
    one whose plural is not the name plus "s".

    Args:
        kind: A member of :data:`LOCATIONS`.

    Returns:
        str: The matching ``SamplingDataset`` constructor keyword.
    """
    return {STATION: "stations", CROSS_SECTION: "cross_sections", ZONE: "zones"}[kind]


def as_named_locations(
    features: Any, kind: str = STATION, crs: Any = None
) -> FeatureCollection:
    """A location group guaranteed to carry the ``name`` column a dataset requires.

    Every producer of a :class:`SamplingDataset` -- a raster sample, a cube extraction, a NetCDF
    extraction -- has to satisfy the same invariant, so the conversion lives here once rather
    than three times.

    A ``name`` column already present is kept as-is. When there is none, names are filled in
    **positionally** (``station_0``, ``station_1``, ...). That is labelling by row order, which
    the caller already has, not inventing identity -- and without it the constructor would refuse
    a perfectly good extraction just because the caller's features were unlabelled.

    Args:
        features: A :class:`~pyramids.feature.FeatureCollection` or any
            :class:`geopandas.GeoDataFrame`-like object with geometry.
        kind: The location kind the names are for, used as the positional prefix.
        crs: A CRS to stamp on the result when ``features`` carries none.

    Returns:
        FeatureCollection: The group, with a ``name`` column.

    Examples:
        - An unlabelled frame gets positional names:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from pyramids.feature.series import as_named_locations
            >>> frame = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
            >>> as_named_locations(frame)["name"].tolist()
            ['station_0', 'station_1']

            ```
        - An existing ``name`` column is left alone:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from pyramids.feature.series import as_named_locations
            >>> frame = gpd.GeoDataFrame(
            ...     {"name": ["gauge_a", "gauge_b"]},
            ...     geometry=[Point(0, 0), Point(1, 1)], crs=4326,
            ... )
            >>> as_named_locations(frame)["name"].tolist()
            ['gauge_a', 'gauge_b']

            ```
    """
    frame = features.copy()
    if NAME_COLUMN not in frame.columns:
        frame[NAME_COLUMN] = [f"{kind}_{index}" for index in range(len(frame))]
    if not isinstance(frame, gpd.GeoDataFrame) or frame.geometry.name not in frame:
        # A plain `DataFrame` of `x`/`y` columns is a documented input to `sample`, and it has no
        # geometry and no CRS. Asking it for either raised `AttributeError: The CRS attribute of
        # a GeoDataFrame without an active geometry column` (M4). Build the geometry here instead.
        frame = gpd.GeoDataFrame(
            frame,
            geometry=gpd.points_from_xy(frame["x"], frame["y"]),
        )
    group = FeatureCollection(frame)
    if group.crs is None:
        stamp_crs(group, crs)
    return group


def _as_wkt(crs: Any) -> str:
    """A CRS as a WKT string, whatever form it arrived in.

    Args:
        crs: A WKT string, or any object with a ``to_wkt`` method (a :mod:`pyproj` CRS).

    Returns:
        str: The WKT.
    """
    return crs if isinstance(crs, str) else crs.to_wkt()


def _epsg_of(crs: Any) -> int | None:
    """The EPSG code of a CRS, or ``None`` when it has none.

    Args:
        crs: A WKT string or a CRS object.

    Returns:
        int | None: The EPSG code, or ``None`` for a CRS that is not registered with one.
    """
    resolved = CRS.from_user_input(crs) if isinstance(crs, str) else crs
    return resolved.to_epsg()


def _same_crs(a: Any, b: Any) -> bool:
    """Whether two declarations name one CRS: they are equal, or they have the same EPSG code.

    Neither test is enough alone. Two spellings of a code can order the axes differently, which makes
    them unequal. And a CRS read from the text ESRI writes can lose its code when it is written as
    WKT again.

    Args:
        a: A WKT string or a CRS object.
        b: The other one.

    Returns:
        bool: `True` for one CRS.
    """
    first, second = CRS.from_user_input(a), CRS.from_user_input(b)
    code = first.to_epsg()
    return first == second or (code is not None and code == second.to_epsg())


def _group_names(group: FeatureCollection | None) -> list[str]:
    """Names of a location group, in row order.

    Args:
        group: The group, or ``None`` when the dataset has no locations of that kind.

    Returns:
        list[str]: The names, or an empty list when the group is absent.
    """
    names: list[str] = (
        [] if group is None else [str(value) for value in group[NAME_COLUMN]]
    )
    return names


def _group_size(group: FeatureCollection | None) -> int:
    """Number of locations in a group.

    Args:
        group: The group, or ``None``.

    Returns:
        int: The row count, or ``0`` when the group is absent.
    """
    return 0 if group is None else int(len(group))


class SamplingDataset:
    """Named sampling geometries, each carrying a series of values.

    Holds point **stations** and polyline **cross-sections** as two separate groups against one
    shared axis, because a single history file carries both and splitting them would duplicate the
    axis, the CRS and the global attributes across two objects a driver would have to keep in step.

    The constructor refuses five states that are representable and meaningless. They are checked
    here, not in a validator the caller has to remember, because this object is handed to code that
    cannot re-check them -- and a location-count mismatch in particular reads back as plausible
    numbers attributed to the wrong location.

    Example:
        >>> import numpy as np
        >>> from pyramids.feature import FeatureCollection
        >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
        >>> gauges = FeatureCollection.from_xyz([0.0, 1.0], [0.0, 1.0], crs=4326)
        >>> gauges["name"] = ["a", "b"]
        >>> variable = SamplingVariable(
        ...     name="level", location="station", shape=(3, 2), _data=np.zeros((3, 2))
        ... )
        >>> dataset = SamplingDataset(
        ...     stations=gauges,
        ...     cross_sections=None,
        ...     variables={"level": variable},
        ...     axis=SeriesAxis(values=np.arange(3.0)),
        ... )
        >>> dataset.n_station, dataset.n_section
        (2, 0)
    """

    def __init__(
        self,
        stations: FeatureCollection | None,
        cross_sections: FeatureCollection | None,
        variables: dict[str, SamplingVariable],
        *,
        zones: FeatureCollection | None = None,
        axis: SeriesAxis,
        global_attributes: dict[str, Any] | None = None,
        crs_wkt: str | None = None,
        layer_coordinate: LayerCoordinate | None = None,
        ragged_layers: RaggedLayers | None = None,
        file_name: str | None = None,
    ):
        """Assemble a dataset from already-built location groups and their variables.

        The low-level constructor. A driver normally reaches this through a ``read_file``
        classmethod rather than calling it directly.

        Args:
            stations: Point features -- a ``name`` column plus geometry. ``None`` when the source
                carries no stations.
            cross_sections: Polyline features -- a ``name`` column plus geometry. ``None`` when the
                source carries none.
            variables: Variables by name. Each one's ``location`` must name a group that is
                present.
            axis: The shared series axis.
            global_attributes: Verbatim file-level attributes.
            crs_wkt: The dataset CRS as WKT. **Authoritative**: a file has one CRS, so both groups
                must agree with it. ``None`` takes the CRS from whichever group is present.
            layer_coordinate: The **uniform** CF vertical coordinate -- every location on the
                same layers. ``None`` for a 2-D dataset or a ragged one.
            ragged_layers: The **ragged** vertical layering, where locations carry different layer
                counts. Mutually exclusive with ``layer_coordinate``: together they would describe
                the vertical axis twice with nothing saying which wins.
            file_name: Source path, for provenance.

        Raises:
            ValueError: Both location groups are ``None``; or a group lacks its ``name`` column; or
                a variable's ``location`` is not one of `LOCATIONS`; or it
                names an absent group; or its leading extent disagrees with the axis length; or its
                location extent disagrees with that group's size; or an ``active`` mask does not
                match its variable's shape; or the groups' CRSs disagree with each other or
                with ``crs_wkt``.
        """
        self._check_groups_present(stations, cross_sections, zones)
        # Loop over LOCATIONS rather than naming the kinds. Naming them is what left `zones`
        # out of `_check_named` and `_resolve_crs` when the third kind was added -- the fourth
        # and fifth time in this change that a hand-written list of kinds dropped the new one.
        incoming = {STATION: stations, CROSS_SECTION: cross_sections, ZONE: zones}
        for kind in LOCATIONS:
            self._check_named(incoming[kind], kind)
        resolved_crs = self._resolve_crs(incoming, crs_wkt)
        # Derived from `incoming`, not written out a third time. These two dicts were the
        # last hand-written kind lists in the constructor; a fourth kind now participates
        # without an edit here.
        sizes = {kind: _group_size(group) for kind, group in incoming.items()}
        present = {kind: group is not None for kind, group in incoming.items()}
        if layer_coordinate is not None and ragged_layers is not None:
            raise ValueError(
                "pass `layer_coordinate` or `ragged_layers`, not both: they describe the vertical "
                "axis twice -- one uniform, one per-location -- and nothing says which wins."
            )
        if ragged_layers is not None and axis.layout == RAGGED:
            raise ValueError(
                "a ragged series axis and `ragged_layers` cannot both be used: a ragged axis "
                "folds the location dimension into a flat observation dimension, and ragged "
                "layers fold it into a flat layer dimension, so the layer extent would vary per "
                "observation. Two independent CSR vectors cannot express that -- it needs a "
                "nested ragged structure, which is not implemented. Use a shared or incomplete "
                "axis with ragged layers, or a ragged axis with uniform layers."
            )
        if ragged_layers is not None:
            vertical_kinds = [kind for kind in LOCATIONS if present[kind]]
            if len(vertical_kinds) != 1:
                raise ValueError(
                    f"`ragged_layers` describes {ragged_layers.n_location} specific locations, "
                    f"but this dataset carries {vertical_kinds}; one per-location layering cannot "
                    f"serve two independent groups."
                )
            if ragged_layers.n_location != sizes[vertical_kinds[0]]:
                raise ValueError(
                    f"`ragged_layers` describes {ragged_layers.n_location} locations but the "
                    f"dataset has {sizes[vertical_kinds[0]]} {vertical_kinds[0]}s; a location "
                    f"would be left with no depths, or depths with no location."
                )
        self._check_variables(
            variables, axis, sizes, present, layer_coordinate, ragged_layers
        )
        self._stations = stations
        self._cross_sections = cross_sections
        self._zones = zones
        self._variables = dict(variables)
        self._axis = axis
        self._global_attributes = dict(global_attributes or {})
        self._crs_wkt = resolved_crs
        self._layer_coordinate = layer_coordinate
        self._ragged_layers = ragged_layers
        self._file_name = file_name

    @staticmethod
    def _check_groups_present(
        stations: FeatureCollection | None,
        cross_sections: FeatureCollection | None,
        zones: FeatureCollection | None,
    ) -> None:
        """Refuse a dataset with no locations at all.

        With no group at all there is nowhere for a value to live, so every variable would be
        unsatisfiable and the object could only ever be empty.

        Args:
            stations: The station group, or ``None``.
            cross_sections: The cross-section group, or ``None``.

        Raises:
            ValueError: Both are ``None``.
        """
        if stations is None and cross_sections is None and zones is None:
            raise ValueError(
                "a SamplingDataset needs at least one location group: `stations`, "
                "`cross_sections` and `zones` are all None, so there is nowhere for a value "
                "to live."
            )

    @staticmethod
    def _check_named(group: FeatureCollection | None, kind: str) -> None:
        """Refuse a location group that cannot be selected from by name.

        Args:
            group: The group, or ``None``.
            kind: Which group it is, for the message.

        Raises:
            ValueError: The group is present but carries no ``name`` column.
        """
        if group is not None and NAME_COLUMN not in group.columns:
            raise ValueError(
                f"the {kind!r} group has no {NAME_COLUMN!r} column, so its locations cannot be "
                f"selected by name. Columns present: {sorted(group.columns)}."
            )

    @staticmethod
    def _resolve_crs(
        groups: dict[str, FeatureCollection | None],
        crs_wkt: str | None,
    ) -> str | None:
        """Settle one CRS for the dataset, refusing disagreement.

        Three sources can carry a CRS -- each group and ``crs_wkt`` -- so one has to be
        authoritative. ``crs_wkt`` is, because a file has one CRS and two groups read out of it
        cannot legitimately differ. Letting them differ would mean a later ``to_crs`` moved one
        group and not the other.

        Args:
            groups: Every location group by kind, present or ``None``. Taken as a mapping rather
                than as one parameter per kind, so a new kind participates automatically instead
                of being silently left out of the agreement.
            crs_wkt: The declared CRS, or ``None`` to adopt the groups'.

        Returns:
            str | None: The resolved CRS as WKT, or ``None`` when nothing declares one.

        Raises:
            ValueError: Two sources declare different CRSs.
        """
        declared: list[tuple[str, Any]] = []
        if crs_wkt is not None:
            declared.append(("crs_wkt", crs_wkt))
        for kind in LOCATIONS:
            group = groups.get(kind)
            if group is not None and group.crs is not None:
                declared.append((kind, group.crs))

        # Each is compared with the next: the first can have lost a code that links the others.
        if not all(_same_crs(a, b) for (_, a), (_, b) in pairwise(declared)):
            shown = {
                name: _epsg_of(value) or _as_wkt(value) for name, value in declared
            }
            raise ValueError(
                f"the CRSs disagree, so one of them would be silently wrong: {shown}. A file has "
                f"one CRS; pass `crs_wkt=` and make every group match it."
            )
        resolved = None if not declared else _as_wkt(declared[0][1])
        return resolved

    @staticmethod
    def _check_variables(
        variables: dict[str, SamplingVariable],
        axis: SeriesAxis,
        sizes: dict[str, int],
        present: dict[str, bool],
        layer_coordinate: LayerCoordinate | None,
        ragged_layers: RaggedLayers | None = None,
    ) -> None:
        """Refuse variables that cannot describe the locations they claim.

        Args:
            variables: The variables, by name.
            axis: The shared series axis.
            sizes: Row count per location kind.
            present: Whether each location kind has a group.
            layer_coordinate: The uniform vertical coordinate, or ``None``.
            ragged_layers: The ragged vertical layering, or ``None``.

        Raises:
            ValueError: A variable's ``location`` is unknown or absent, its leading extent
                disagrees with the axis, its location extent disagrees with the group, or its
                ``active`` mask does not match its shape.
        """
        _check_axis_locations(axis, sizes, present)
        for name, variable in variables.items():
            _check_variable_location(name, variable, present)
            _check_variable_extents(
                name, variable, axis, sizes[variable.location], ragged_layers
            )
            _check_layer_extent(name, variable, layer_coordinate)
            _check_active_mask(name, variable)

    @property
    def stations(self) -> FeatureCollection | None:
        """The point station group, or ``None``."""
        return self._stations

    @property
    def cross_sections(self) -> FeatureCollection | None:
        """The polyline cross-section group, or ``None``."""
        return self._cross_sections

    @property
    def zones(self) -> FeatureCollection | None:
        """The area-zone group, or ``None``.

        A zone's value is an aggregate **over** its area -- a catchment's mean rainfall -- which
        is neither a sample at a point nor a quantity integrated across a line, which is why it
        is a third kind rather than a polygon filed under one of the other two.
        """
        return self._zones

    @property
    def variables(self) -> dict[str, SamplingVariable]:
        """The variables, by name. A copy, so mutating it cannot desynchronise the invariants."""
        return dict(self._variables)

    @property
    def variable_names(self) -> list[str]:
        """Names of every variable, both location kinds in one namespace."""
        return list(self._variables)

    @property
    def axis(self) -> np.ndarray:
        """The series axis values."""
        return self._axis.values

    @property
    def axis_name(self) -> str:
        """What the series axis is -- ``"time"`` for a history file, ``"band"`` for a raster."""
        return self._axis.name

    def _rebuild(self, **overrides: Any) -> SamplingDataset:
        """A copy of this dataset with some fields replaced.

        **Every** derived operation goes through here. Before this existed, ``to_crs`` and
        ``_subset`` each hand-wrote the constructor's argument list, and each had already lost a
        field: ``to_crs`` dropped both vertical coordinates and the global attributes, and
        ``_subset`` forwarded ``layer_coordinate`` but not ``ragged_layers``. Any field added to
        the constructor later would have been dropped by both, by default, with no test failing.

        One list, in one place, is the structural fix for that class of defect rather than for its
        instances.

        Args:
            **overrides: Constructor arguments to replace. Anything not named is carried over.

        Returns:
            SamplingDataset: The new dataset. Built through ``type(self)`` so a subclass survives.
        """
        fields: dict[str, Any] = {
            # The groups come from the one canonical mapping, so this list cannot fall behind
            # `LOCATIONS` the way the other four copies of it did.
            **{_group_keyword(kind): group for kind, group in self._groups().items()},
            "variables": self._variables,
            "axis": self._axis,
            "global_attributes": self._global_attributes,
            "crs_wkt": self._crs_wkt,
            "layer_coordinate": self._layer_coordinate,
            "ragged_layers": self._ragged_layers,
            "file_name": self._file_name,
        }
        fields.update(overrides)
        return type(self)(**fields)

    @property
    def axis_layout(self) -> str:
        """Which storage mode the series axis is in -- see :class:`SeriesAxis`.

        Returns:
            str: ``"orthogonal"``, ``"incomplete"`` or ``"ragged"``.

        Examples:
            - A shared axis reports the orthogonal layout:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> dataset.axis_layout
                'orthogonal'

                ```
        """
        return self._axis.layout

    def _location_index(self, name: str, kind: str | None = None) -> tuple[str, int]:
        """Find a location by name, in one group or across all of them.

        Args:
            name: The location name.
            kind: Search only this group. ``None`` searches every group in ``LOCATIONS`` order
                and takes the first match -- fine for a single-group dataset, but a station, a
                cross-section and a zone may all share a name, so a caller that knows the kind
                should say so.

        Returns:
            tuple[str, int]: Its kind and row position.

        Raises:
            KeyError: No location of that name in the searched group(s). A typo must not read
                some other location's run.
        """
        searched = LOCATIONS if kind is None else (kind,)
        for candidate in searched:
            names = _group_names(self._group_of(candidate))
            if name in names:
                return candidate, names.index(name)
        raise KeyError(
            f"no location named {name!r} in {list(searched)}; this dataset carries stations "
            f"{self.station_names}, cross-sections {self.section_names} and zones "
            f"{self.zone_names}."
        )

    def series_for(
        self, name: str, variable: str, kind: str | None = None
    ) -> np.ndarray:
        """One location's series for one variable, whatever the axis layout.

        One accessor across all three modes, because otherwise every caller writes the
        layout branch itself and each writes it slightly differently. For a ragged axis this is
        the run between that location's CSR offsets; for a rectangular one it is its column.

        Args:
            name: The location name.
            variable: The variable name.
            kind: Which location group ``name`` belongs to. ``None`` searches every group and takes
                the first match, which is fine for a single-group dataset -- but a station, a
                cross-section and a zone may all share a name, so a caller that knows the kind
                should say so.

        Returns:
            numpy.ndarray: That location's values, in axis order.

        Raises:
            KeyError: The location or the variable is absent.

        Example:
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([0.0, 1.0], [0.0, 1.0], crs=4326)
            >>> gauges["name"] = ["a", "b"]
            >>> flat = SamplingVariable(
            ...     name="level", location="station", shape=(5,), _data=np.arange(5.0)
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges,
            ...     cross_sections=None,
            ...     variables={"level": flat},
            ...     axis=SeriesAxis(values=np.arange(5.0), counts=np.array([2, 3])),
            ... )
            >>> dataset.series_for("b", "level").tolist()
            [2.0, 3.0, 4.0]
        """
        kind, position = self._location_index(name, kind)
        data = np.asarray(self[variable].data)
        if self._axis.layout == RAGGED:
            offsets = self._axis.require_offsets()
            run = data[offsets[position] : offsets[position + 1]]
        else:
            run = data[:, position]
        _ = kind
        return run

    def axis_for(self, name: str, kind: str | None = None) -> np.ndarray:
        """One location's axis values, whatever the layout.

        Read through the **same** offsets as :meth:`series_for`, so the coordinates cannot drift
        out of step with the values they label.

        Args:
            name: The location name.
            kind: Which location group ``name`` belongs to. ``None`` searches every group and takes
                the first match, which is fine for a single-group dataset -- but a station, a
                cross-section and a zone may all share a name, so a caller that knows the kind
                should say so.

        Returns:
            numpy.ndarray: That location's axis values.

        Raises:
            KeyError: No location of that name.
        """
        _, position = self._location_index(name, kind)
        values = np.asarray(self._axis.values)
        layout = self._axis.layout
        if layout == RAGGED:
            offsets = self._axis.require_offsets()
            run = values[offsets[position] : offsets[position + 1]]
        elif layout == INCOMPLETE:
            run = values[position]
        else:
            run = values
        return run

    @property
    def series_axis(self) -> SeriesAxis:
        """The axis object itself, for callers that need its name and values together."""
        return self._axis

    @property
    def n_station(self) -> int:
        """Number of point stations, or ``0`` when there are none."""
        return _group_size(self._stations)

    @property
    def n_section(self) -> int:
        """Number of polyline cross-sections, or ``0`` when there are none."""
        return _group_size(self._cross_sections)

    @property
    def n_zone(self) -> int:
        """Number of area zones, or ``0`` when there are none.

        See :attr:`zones` for what distinguishes a zone from a station or a cross-section.
        """
        return _group_size(self._zones)

    @property
    def station_names(self) -> list[str]:
        """Station names, in row order."""
        return _group_names(self._stations)

    @property
    def section_names(self) -> list[str]:
        """Cross-section names, in row order."""
        return _group_names(self._cross_sections)

    @property
    def zone_names(self) -> list[str]:
        """Zone names, in row order.

        Usable with ``sel(names=..., kind="zone")``; pass the kind when more than one group is
        present, since a station and a zone may share a name.
        """
        return _group_names(self._zones)

    @property
    def global_attributes(self) -> dict[str, Any]:
        """File-level attributes, verbatim."""
        return dict(self._global_attributes)

    @property
    def crs_wkt(self) -> str | None:
        """The dataset CRS as WKT, or ``None`` when nothing declared one."""
        return self._crs_wkt

    @property
    def file_name(self) -> str | None:
        """Source path, when the dataset came from a file."""
        return self._file_name

    @property
    def epsg(self) -> int | None:
        """The dataset CRS as an EPSG code, or `None` when it has none or is not an EPSG CRS.

        The locations are asked after :attr:`crs_wkt`. A CRS read from the text ESRI writes can lose
        its code when it is stored as WKT, and the locations still have it as it was read.
        """
        groups = (self._stations, self._cross_sections, self._zones)
        declared = [
            self._crs_wkt,
            *(group.crs for group in groups if group is not None),
        ]
        codes = (_epsg_of(crs) for crs in declared if crs is not None)
        return next((code for code in codes if code is not None), None)

    @classmethod
    def read_file(
        cls, path: str, driver: str | None = None, lazy: bool = True, **options: Any
    ) -> SamplingDataset:
        """Read a station/cross-section file through a registered sampling driver.

        pyramids itself ships no sampling reader: the formats are model-specific, so they live in
        plugins that register under the ``pyramids.sampling_drivers`` entry-point group. This is
        the dispatch into them.

        The import of the registry is **inside** this method, not at module scope, to break the
        cycle between ``series`` and ``_sampling_drivers`` -- the driver module documents the
        ``SamplingDataset`` it returns and this module dispatches into the driver module. It is
        the documented carveout for exactly that case, and it is pushed to the smallest scope
        that needs it.

        Args:
            path: The source to read.
            driver: Name of the driver to use. Required while no driver declares a matching
                suffix, because there is nothing to infer from.
            lazy: Whether to defer reading the value tables.
            **options: Format-specific settings, passed to the driver uninterpreted.

        Returns:
            SamplingDataset: Whatever the driver returned.

        Raises:
            DriverNotExistError: ``driver`` names no installed driver.
            ValueError: ``driver`` is ``None``. Nothing can be inferred yet, so a clear refusal
                beats guessing.
            TypeError: The driver returned something other than a :class:`SamplingDataset`. A
                misbehaving plugin should fail here, naming itself, rather than somewhere less
                obvious downstream.
        """
        # Cycle-break: _sampling_drivers references SamplingDataset in its docs/protocol, and
        # this module dispatches into it. Scoped to this method, per the repo's carveout.
        from pyramids.feature._sampling_drivers import resolve_driver, sampling_drivers

        if driver is None:
            raise ValueError(
                f"pass `driver=` to read {path!r}: pyramids ships no sampling reader, and "
                f"suffix-based selection is not wired yet. Installed drivers: "
                f"{sorted(sampling_drivers()) or 'none'}."
            )
        result = resolve_driver(driver)().read(path, lazy=lazy, **options)
        if not isinstance(result, cls):
            raise TypeError(
                f"the {driver!r} sampling driver returned {type(result).__name__}, not a "
                f"{cls.__name__}. A driver's `read` must return the dataset type, or every "
                f"caller downstream of it fails somewhere less obvious."
            )
        return result

    def __getitem__(self, name: str) -> SamplingVariable:
        """A variable by name.

        Args:
            name: The variable name.

        Returns:
            SamplingVariable: The variable.

        Raises:
            KeyError: No variable of that name, with the available names in the message.
        """
        if name not in self._variables:
            raise KeyError(
                f"no variable {name!r} in this SamplingDataset; it carries "
                f"{sorted(self._variables)}."
            )
        return self._variables[name]

    def __contains__(self, name: object) -> bool:
        """Whether a variable of that name is present.

        Args:
            name: The name to test.

        Returns:
            bool: ``True`` when present.
        """
        return name in self._variables

    @property
    def layer_coordinate(self) -> LayerCoordinate | None:
        """The CF vertical coordinate of a 3-D record's layers, or ``None`` when 2-D."""
        return self._layer_coordinate

    @property
    def ragged_layers(self) -> RaggedLayers | None:
        """The per-location vertical layering, or ``None`` when depth is uniform or absent."""
        return self._ragged_layers

    @property
    def layer_counts(self) -> np.ndarray | None:
        """Per-location layer counts, or ``None`` when the dataset has no vertical axis.

        This distinguishes the two reasons :attr:`n_layer` can be ``None``: a ragged dataset has
        layers but no single count, while a 2-D one has no layers at all. For a uniform dataset
        every location has the same count, repeated.

        Returns:
            numpy.ndarray | None: One count per location, or ``None`` when there is no vertical
            axis at all.
        """
        if self._ragged_layers is not None:
            counts = np.asarray(self._ragged_layers.counts)
        elif self._layer_coordinate is not None:
            kinds = [kind for kind in LOCATIONS if self._group_of(kind) is not None]
            total = sum(_group_size(self._group_of(kind)) for kind in kinds)
            counts = np.full(
                total, len(np.asarray(self._layer_coordinate.values)), dtype="int64"
            )
        else:
            counts = None
        return counts

    def profile_for(
        self, name: str, variable: str, kind: str | None = None
    ) -> np.ndarray:
        """One location's depth profile for one variable, on a ragged-depth dataset.

        The vertical counterpart of :meth:`series_for`: the columns between that location's
        vertical CSR offsets.

        Args:
            name: The location name.
            variable: The variable name.
            kind: Which location group ``name`` belongs to. ``None`` searches every group and takes
                the first match, which is fine for a single-group dataset -- but a station, a
                cross-section and a zone may all share a name, so a caller that knows the kind
                should say so.

        Returns:
            numpy.ndarray: That location's values, ``(..., n_layer_for_it)``.

        Raises:
            KeyError: The location or the variable is absent.
            ValueError: The dataset has no ragged vertical layering.
        """
        if self._ragged_layers is None:
            raise ValueError(
                "this dataset has no `ragged_layers`, so there is no per-location layer run to "
                "slice; read the variable directly, or use `layers_for` for its uniform depths."
            )
        _, position = self._location_index(name, kind)
        offsets = self._ragged_layers.offsets
        data = np.asarray(self[variable].data)
        return data[..., offsets[position] : offsets[position + 1]]

    def layers_for(self, name: str, kind: str | None = None) -> np.ndarray:
        """One location's layer coordinates, whatever the depth mode.

        One accessor across both, or every caller writes the uniform-versus-ragged branch itself.

        Args:
            name: The location name.
            kind: Which location group ``name`` belongs to. ``None`` searches every group and takes
                the first match, which is fine for a single-group dataset -- but a station, a
                cross-section and a zone may all share a name, so a caller that knows the kind
                should say so.

        Returns:
            numpy.ndarray: Its layer values.

        Raises:
            KeyError: No location of that name.
            ValueError: The dataset has no vertical axis at all.
        """
        _, position = self._location_index(name, kind)
        if self._ragged_layers is not None:
            values = self._ragged_layers.layers_for(position)
        elif self._layer_coordinate is not None:
            values = np.asarray(self._layer_coordinate.values)
        else:
            raise ValueError(
                "this dataset has no vertical axis, so no location has layer coordinates; both "
                "`layer_coordinate` and `ragged_layers` are None."
            )
        return values

    @property
    def n_layer(self) -> int | None:
        """Number of vertical layers, or ``None`` when there is no vertical axis.

        ``None`` for two different reasons, which :attr:`layer_counts` distinguishes: a 2-D
        dataset has no vertical axis at all, and a ragged one has layers but no single count, so
        reporting one number would be a lie.
        """
        coordinate = self._layer_coordinate
        return (
            None if coordinate is None else int(np.asarray(coordinate.values).shape[0])
        )

    @property
    def bounds(self) -> Bbox:
        """Extent covering every location of every kind, as `(minx, miny, maxx, maxy)`.

        The union of both groups rather than either alone: a bbox covering only the stations would
        clip the cross-sections out of any later spatial query built from it.

        Returns:
            Bbox: The extent.

        Examples:
            - The extent spans every location of every kind:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> dataset.bounds
                (3.0, 51.0, 5.0, 53.0)

                ```
        """
        extents = [
            group.total_bounds for group in self._groups().values() if group is not None
        ]
        stacked = np.vstack(extents)
        extent = (
            float(stacked[:, 0].min()),
            float(stacked[:, 1].min()),
            float(stacked[:, 2].max()),
            float(stacked[:, 3].max()),
        )
        return extent

    def _resolve_kind(self, kind: str | None) -> str:
        """Settle which location group a name-based selection means.

        Args:
            kind: The caller's choice, or ``None`` to infer it.

        Returns:
            str: The resolved kind.

        Raises:
            ValueError: ``kind`` is ``None`` while both groups are present -- a station and a
                cross-section may legitimately share a name, so guessing would silently pick one
                of two different locations; or ``kind`` names a group this dataset does not have.
        """
        available = [name for name in LOCATIONS if self._group_of(name) is not None]
        if kind is None:
            if len(available) != 1:
                raise ValueError(
                    f"pass `kind=` to say which group the names belong to: this dataset carries "
                    f"{available}, and a station and a cross-section may share a name."
                )
            resolved = available[0]
        else:
            if kind not in LOCATIONS:
                raise ValueError(
                    f"kind must be one of {list(LOCATIONS)}, got {kind!r}."
                )
            if self._group_of(kind) is None:
                raise ValueError(
                    f"this dataset has no {kind!r} group; it carries {available}."
                )
            resolved = kind
        return resolved

    def _require_group(self, kind: str) -> FeatureCollection:
        """The location group for a kind, which the caller has already established is present.

        ``_resolve_kind`` refuses a kind whose group is absent, so every call here is after that
        check -- but that guarantee lives in control flow, which a type checker cannot follow. This
        makes it a real runtime guarantee as well, so the invariant cannot rot into a
        ``NoneType`` attribute error if a future caller skips ``_resolve_kind``.

        Args:
            kind: One of `LOCATIONS` -- ``"station"``, ``"cross_section"`` or ``"zone"``.

        Returns:
            FeatureCollection: The group.

        Raises:
            ValueError: The group is absent.
        """
        group = self._group_of(kind)
        if group is None:  # pragma: no cover - unreachable: _resolve_kind refuses first
            raise ValueError(f"this dataset has no {kind!r} group.")
        return group

    @property
    def location_counts(self) -> dict[str, int]:
        """How many locations this dataset holds of each kind.

        Derived from `_groups`, so every kind in `LOCATIONS` is present without being named.
        This exists so code OUTSIDE this module can iterate the kinds too: the CF writer's
        dropped-variable warning was keyed by a hand-written list of kinds, and because that
        warning only reads its dict, a kind missing from the list would not raise -- it would
        return early and drop that kind's variables in silence.

        Returns:
            dict[str, int]: One entry per kind in `LOCATIONS`, zero where that group is absent.

        Examples:
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import (
            ...     SamplingDataset,
            ...     SamplingVariable,
            ...     SeriesAxis,
            ... )
            >>> gauges = FeatureCollection.from_xyz([0.0, 1.0], [50.0, 51.0], crs=4326)
            >>> gauges["name"] = ["a", "b"]
            >>> dataset = SamplingDataset(
            ...     stations=gauges,
            ...     cross_sections=None,
            ...     variables={
            ...         "value": SamplingVariable(
            ...             name="value",
            ...             location="station",
            ...             shape=(2, 2),
            ...             _data=np.zeros((2, 2)),
            ...         )
            ...     },
            ...     axis=SeriesAxis(values=np.arange(2.0)),
            ...     crs_wkt=gauges.crs.to_wkt(),
            ... )
            >>> dataset.location_counts == {
            ...     "station": 2,
            ...     "cross_section": 0,
            ...     "zone": 0,
            ... }
            True
        """
        return {kind: _group_size(group) for kind, group in self._groups().items()}

    def _group_of(self, kind: str) -> FeatureCollection | None:
        """The location group for a kind.

        Args:
            kind: One of `LOCATIONS` -- ``"station"``, ``"cross_section"`` or ``"zone"``.

        Returns:
            FeatureCollection | None: The group, or ``None`` when absent.
        """
        return self._groups()[kind]

    def _groups(self) -> dict[str, FeatureCollection | None]:
        """Every location group by kind, in ``LOCATIONS`` order.

        The single mapping every group-aware path reads. Before this existed there were four
        hand-written copies of it -- in ``_group_of``, ``_subset``, ``to_crs`` and ``_rebuild``
        -- plus two constructor calls that named the kinds individually, and adding a third kind
        had to find all six. It did not: ``_check_named`` and ``_resolve_crs`` were missed, so an
        unnamed zone group constructed and then raised ``KeyError: 'name'``, and a disagreeing
        zone CRS was accepted and made ``bounds`` union two coordinate spaces.

        Returns:
            dict[str, FeatureCollection | None]: Group per kind, ``None`` where absent.
        """
        return {
            STATION: self._stations,
            CROSS_SECTION: self._cross_sections,
            ZONE: self._zones,
        }

    def _axis_positions(self, axis: Any, by_value: bool) -> np.ndarray:
        """Positions along the series axis that a selection refers to.

        Args:
            axis: A slice, an index/value sequence, or a single index/value.
            by_value: ``True`` to match axis *values*, ``False`` to take positions.

        Returns:
            numpy.ndarray: The positions, in the order asked for.

        Raises:
            KeyError: ``by_value`` and a requested value is not on the axis. Dropping it silently
                would return a shorter series than the caller asked for.
        """
        if self._axis.layout == RAGGED:
            raise ValueError(
                f"the {self._axis.name!r} axis is ragged, so a step selection has no single "
                f"meaning: each location owns its own run, and slicing the flat observation array "
                f"would cut across location boundaries. Select locations instead "
                f"(`sel(names=...)`), which takes whole runs."
            )
        values = np.asarray(self._axis.values)
        # `len(values)` is n_location on a 2-D (incomplete) axis, not the step count, so the index
        # range has to come from `len(self._axis)`, which returns shape[-1] for 2-D. Using
        # len(values) made every selection form on the incomplete layout fail, with a message
        # blaming the dataset for its station count (M1).
        n_step = len(self._axis)
        if values.ndim > 1 and by_value:
            raise ValueError(
                f"the {self._axis.name!r} axis is per-location, so each location has its own "
                f"values at the same step index and a by-value selection has no single meaning: "
                f"{values[0][0]!r} and {values[1][0]!r} are both step 0. Select by POSITION "
                f"instead (`isel(axis=...)`), which means the same step for every location, and "
                f"read a location's own values with `axis_for(name)`."
            )
        steps = values
        if isinstance(axis, slice):
            positions = np.arange(n_step)[axis]
        elif not by_value:
            positions = np.atleast_1d(np.asarray(axis, dtype="int64"))
        else:
            wanted = np.atleast_1d(np.asarray(axis))
            found = []
            for value in wanted:
                matches = np.flatnonzero(steps == value)
                if matches.size == 0:
                    raise KeyError(
                        f"{value!r} is not on the {self._axis.name!r} axis; it runs "
                        f"{steps[0]!r}..{steps[-1]!r} with {n_step} steps."
                    )
                found.append(int(matches[0]))
            positions = np.asarray(found, dtype="int64")
        return positions

    def _layer_positions(self, layer: Any) -> np.ndarray:
        """Vertical positions a layer selection refers to.

        Positional rather than by value: a depth is a float, and selecting one by equality is a
        trap -- ``-3.0`` read from a file is not reliably the ``-3.0`` a caller types.

        Args:
            layer: A slice, index sequence, or single index.

        Returns:
            numpy.ndarray: The positions.

        Raises:
            ValueError: The dataset's depth is **ragged**, so one index does not name one level
                across it -- each location has its own number of layers; or the dataset has no
                vertical axis at all. The two are different states and get different messages.
        """
        if self._layer_coordinate is None:
            # Two different states, and saying "no vertical axis" for the ragged one is simply
            # untrue -- the dataset HAS layers, it just has a different number of them per
            # location, so one index does not name one level across the dataset (R2-M3).
            if self._ragged_layers is not None:
                raise ValueError(
                    f"this dataset's depth is ragged -- its locations carry "
                    f"{np.asarray(self._ragged_layers.counts).tolist()} layers respectively -- so "
                    f"a single layer index does not name one level across the dataset. Read one "
                    f"location's profile with `profile_for(name, variable)`, or select the "
                    f"location first with `sel(names=[name])`, which takes its whole layer run."
                )
            raise ValueError(
                "this dataset has no vertical axis, so there are no layers to select; "
                "`layer_coordinate` and `ragged_layers` are both None."
            )
        count = len(np.asarray(self._layer_coordinate.values))
        if isinstance(layer, slice):
            positions = np.arange(count)[layer]
        else:
            positions = np.atleast_1d(np.asarray(layer, dtype="int64"))
        return positions

    def _name_positions(self, kind: str, names: Any) -> np.ndarray:
        """Row positions of the named locations, in the order asked for.

        Order is preserved rather than sorted: a caller asking for ``c, a`` and receiving ``a, c``
        would have every downstream label misaligned against the values.

        Args:
            kind: Which group to look in.
            names: The location names.

        Returns:
            numpy.ndarray: The row positions.

        Raises:
            KeyError: A name is not in that group, with the available names in the message.
        """
        available = _group_names(self._group_of(kind))
        index = {name: position for position, name in enumerate(available)}
        positions = []
        for name in np.atleast_1d(np.asarray(names, dtype=object)):
            key = str(name)
            if key not in index:
                raise KeyError(
                    f"no {kind} named {key!r}; this dataset carries {available}."
                )
            positions.append(index[key])
        return np.asarray(positions, dtype="int64")

    def _subset(
        self,
        kind: str | None,
        location_positions: np.ndarray | None,
        axis_positions: np.ndarray | None,
        layer_positions: np.ndarray | None = None,
    ) -> SamplingDataset:
        """Build the dataset a selection describes.

        Args:
            kind: The group a location selection applies to, or ``None`` for an axis-only
                selection that keeps both groups.
            location_positions: Row positions to keep in ``kind``'s group, or ``None`` to keep all.
            axis_positions: Axis positions to keep, or ``None`` to keep all.
            layer_positions: Vertical positions to keep, or ``None`` to keep all.

        Returns:
            SamplingDataset: The selected dataset. When ``kind`` is given, the other group and its
            variables are dropped -- keeping a station variable on a section-only result would
            violate the absent-group invariant.
        """
        axis = _select_axis(self._axis, axis_positions, location_positions, kind)
        groups: dict[str, FeatureCollection | None] = self._groups()
        if kind is not None:
            # `kind` is non-None only when the caller named locations: both `sel` and `isel`
            # derive it as `None if locations is None else self._resolve_kind(kind)`. So
            # `location_positions` is non-None here by construction, and a second check on it
            # would be a branch that cannot be taken either way.
            for other in LOCATIONS:
                if other != kind:
                    groups[other] = None
            group = self._require_group(kind)
            groups[kind] = FeatureCollection(
                group.iloc[location_positions].reset_index(drop=True)
            )
        layer_coordinate = _select_layers(self._layer_coordinate, layer_positions)
        ragged_layers = _select_ragged_layers(
            self._ragged_layers, location_positions, kind
        )
        # Ragged depth folds the location dimension INTO the layer dimension, so a location
        # selection selects layer RUNS, not columns. Passing location_positions straight through
        # made sel(names=["g1"]) take layer column 1 -- which for a one-layer station returns the
        # right answer by coincidence and for any other station a plausible wrong one (H3).
        depth_runs = _layer_runs(self._ragged_layers, location_positions, kind)
        # M2: the same for a ragged SERIES axis -- whole observation runs, not columns.
        series_runs = _series_runs(self._axis, location_positions, kind)
        variables = {
            name: _select_variable(
                variable,
                axis_positions,
                None
                if (depth_runs is not None or series_runs is not None)
                else location_positions,
                kind,
                layer_positions,
                series_runs,
                depth_runs,
            )
            for name, variable in self._variables.items()
            if kind is None or variable.location == kind
        }
        return self._rebuild(
            # Spread, not three named arguments: enumerating the kinds here is what dropped
            # `zones` when the third kind was added, even though `_rebuild` already knew it.
            **{_group_keyword(kind): group for kind, group in groups.items()},
            variables=variables,
            axis=axis,
            layer_coordinate=layer_coordinate,
            ragged_layers=ragged_layers,
        )

    def isel(
        self,
        axis: Any = None,
        kind: str | None = None,
        locations: Any = None,
        layer: Any = None,
    ) -> SamplingDataset:
        """Select by position along the axis and/or within a location group.

        What a location selection means depends on the dataset's shape, and the selection follows
        it rather than always slicing a column:

        - **rectangular** (shared or per-location axis, uniform depth): a column selection.
        - **ragged axis**: a run selection. Each location owns its own stretch of the flat
          observation array, so whole runs are taken and ``counts`` is kept in step.
        - **ragged depth**: a layer-run selection, because ragged depth folds the location
          dimension into the layer dimension. ``ragged_layers`` is subset alongside the values,
          so the depths keep describing the columns they are attached to.

        Args:
            axis: A slice, index sequence, or single index into the series axis. ``None`` keeps
                every step.
            kind: Which location group ``locations`` applies to. Required when both groups are
                present and ``locations`` is given.
            locations: Row positions to keep. ``None`` keeps every location.
            layer: Vertical positions to keep -- a slice, index sequence, or single index.
                ``None`` keeps every layer. Reduces the ``layer_coordinate`` alongside the values,
                so the depths never drift out of step with what they describe.

        Returns:
            SamplingDataset: The selection. Every field of the original is carried over except
            the ones the selection replaces -- including both vertical coordinates, the global
            attributes and the file name.

        Raises:
            ValueError: ``axis`` is given on a **ragged** axis. A positional step selection has
                no single meaning there: each location owns its own run, so slicing the flat
                observation array would cut across location boundaries. Select locations instead.
            KeyError: An axis value was asked for that the axis does not carry.

        Example:
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([0.0], [0.0], crs=4326)
            >>> gauges["name"] = ["a"]
            >>> variable = SamplingVariable(
            ...     name="level", location="station", shape=(3, 1), _data=np.arange(3.0).reshape(3, 1)
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges,
            ...     cross_sections=None,
            ...     variables={"level": variable},
            ...     axis=SeriesAxis(values=np.arange(3.0)),
            ... )
            >>> dataset.isel(axis=slice(0, 2))["level"].shape
            (2, 1)
        """
        resolved_kind = None if locations is None else self._resolve_kind(kind)
        location_positions = (
            None
            if locations is None
            else np.atleast_1d(np.asarray(locations, dtype="int64"))
        )
        axis_positions = (
            None if axis is None else self._axis_positions(axis, by_value=False)
        )
        layer_positions = None if layer is None else self._layer_positions(layer)
        return self._subset(
            resolved_kind, location_positions, axis_positions, layer_positions
        )

    def sel(
        self,
        axis: Any = None,
        kind: str | None = None,
        names: Any = None,
        layer: Any = None,
    ) -> SamplingDataset:
        """Select by axis value and/or by location name.

        Args:
            axis: Axis values to keep. ``None`` keeps every step.
            kind: Which location group ``names`` belongs to. Required when both groups are
                present, because a station and a cross-section may share a name.
            names: Location names to keep, in the order they should come back.
            layer: Vertical positions to keep. Positional even here, because a depth is a float
                and matching one by equality is a trap.

        Returns:
            SamplingDataset: The selection.

        Raises:
            KeyError: A name or axis value is absent.
            ValueError: ``names`` is given, both groups are present, and ``kind`` is not; or
                ``axis`` is given on a **ragged** axis, where a step selection has no single
                meaning because each location owns its own run -- select locations instead, which
                takes whole runs; or ``axis`` is given on a **per-location** (incomplete) axis,
                where the same step index holds a different value per location, so matching by
                value has no single answer -- use ``isel(axis=...)``, which means the same step
                everywhere, and :meth:`axis_for` to read one location's own values.

        Note:
            A name selection follows the dataset's shape, exactly as :meth:`isel`'s positional
            one does: a column selection when rectangular, a run selection on a ragged axis, and
            a layer-run selection under ragged depth. See :meth:`isel` for the full table.

        Examples:
            - Pick one gauge by name and read its column:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> picked = dataset.sel(names=["gauge_b"])
                >>> picked.station_names
                ['gauge_b']
                >>> picked["waterlevel"].data[:, 0].tolist()
                [10.0, 11.0, 12.0, 13.0]

                ```
            - Order is the order you ask for, not sorted:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> dataset.sel(names=["gauge_c", "gauge_a"]).station_names
                ['gauge_c', 'gauge_a']

                ```
            - Select axis steps by value:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> dataset.sel(axis=[1.0, 2.0]).axis.tolist()
                [1.0, 2.0]

                ```
        """
        resolved_kind: str | None = None
        location_positions: np.ndarray | None = None
        if names is not None:
            resolved_kind = self._resolve_kind(kind)
            location_positions = self._name_positions(resolved_kind, names)
        axis_positions = (
            None if axis is None else self._axis_positions(axis, by_value=True)
        )
        layer_positions = None if layer is None else self._layer_positions(layer)
        return self._subset(
            resolved_kind, location_positions, axis_positions, layer_positions
        )

    def to_feature_collection(
        self, kind: str | None = None, reducer: Callable[..., Any] | None = None
    ) -> FeatureCollection:
        """One location group as a vector layer, with each variable as a column.

        A :class:`~pyramids.feature.FeatureCollection` is a ``GeoDataFrame``, so it holds **one
        scalar per row**. A multi-step series therefore has to be collapsed, and that is lossy --
        so the caller names the reduction. Choosing a default (first? mean? last?) would quietly
        answer a different question than the one asked.

        Args:
            kind: Which group to export. Optional when only one group is present.
            reducer: Callable applied along the axis, e.g. :func:`numpy.mean` or
                :func:`numpy.max`. Required when the axis has more than one step; ignored when it
                has exactly one, where there is nothing to collapse.

        Returns:
            FeatureCollection: The group's geometry and names, plus one column per variable
            located on it. Cross-section geometry stays a polyline.

        Raises:
            ValueError: The axis has more than one step and no ``reducer`` was given; or the
                variables still carry more than one vertical level, which is refused rather than
                collapsed by a guess -- see :meth:`reduce`.

        Examples:
            - Collapse to one value per gauge with an explicit reducer:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> collection = dataset.to_feature_collection("station", reducer=np.max)
                >>> collection["waterlevel"].tolist()
                [3.0, 13.0, 23.0]
                >>> list(collection["name"])
                ['gauge_a', 'gauge_b', 'gauge_c']

                ```
            - Without a reducer a multi-step axis is refused, because collapsing it is lossy:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> dataset.to_feature_collection("station")
                Traceback (most recent call last):
                    ...
                ValueError: the 'time' axis has 4 steps, so each location has a series rather than...

                ```
        """
        resolved = self._resolve_kind(kind)
        group = self._require_group(resolved)
        self._refuse_vertical_reduction(resolved)
        if self._axis.layout == RAGGED:
            return self._reduce_ragged(resolved, group, reducer)
        n_axis = len(self._axis)
        collapse: Callable[[np.ndarray], Any]
        if n_axis == 1:
            collapse = _first_step
        elif reducer is None:
            raise ValueError(
                f"the {self._axis.name!r} axis has {n_axis} steps, so each location has a series "
                f"rather than one value; pass `reducer=` (e.g. numpy.mean) to say how it should "
                f"be collapsed into a single column."
            )
        else:
            collapse = _along_axis(reducer)
        frame = group.copy()
        for name, variable in self._variables.items():
            if variable.location != resolved:
                continue
            frame[name] = _as_column(collapse(_without_nodata(variable)))
        return FeatureCollection(frame)

    def _refuse_vertical_reduction(self, kind: str) -> None:
        """Refuse to collapse a dataset whose values still have a vertical dimension.

        A FeatureCollection column holds one value per location, so a variable with layers has to
        lose them somehow -- and there is no single right way to do that: the surface layer, the
        bed, a depth-average and a column maximum are all defensible, and picking one silently
        would attribute a number to a location that nobody asked for.

        Without this, pandas raised ``Expected a 1D array, got an array with shape (3, 2)`` from
        inside a public method, naming neither the variable nor the vertical dimension (R2-M5).

        Args:
            kind: The location group being reduced.

        Raises:
            ValueError: A variable on ``kind`` has more than two dimensions, or the dataset's
                depth is ragged.
        """
        # `shape[2] > 1`, matching the writer's rule: a trailing layer extent of ONE is a
        # single level and collapses fine. Testing `len(shape) > 2` alone refused the result of
        # `isel(layer=[0])` -- the very remedy this method's own message prescribes.
        # `_has_depth` is the ONE layout-aware test in this file, and this guard must ask it
        # rather than re-derive the rank. Re-deriving missed a ragged axis with uniform layers --
        # where a layered variable is `(total_obs, n_layer)`, rank 2 -- so `reduce()` silently
        # averaged over time AND depth (measured 1.5 / 6.5) while the rectangular equivalent of
        # the same dataset was refused. That asymmetry is the exact failure the refusal below
        # exists to prevent, and it was the fifth consumer of the vertical rule to learn it
        # separately.
        # Ragged depth is checked FIRST, because it has no single level to choose and so
        # needs its own advice. Letting the generic check fire first told a ragged-depth
        # caller to `isel(layer=[0])`, which that layout refuses by name -- the same
        # recommend-a-broken-path mistake H1 and R2-M3 were both about.
        if self._ragged_layers is not None:
            raise ValueError(
                f"this dataset's depth is ragged -- its locations carry "
                f"{np.asarray(self._ragged_layers.counts).tolist()} layers respectively -- so "
                f"collapsing to one value per location would mix a different number of depths "
                f"per row. Read profiles with `profile_for(name, variable)` instead."
            )
        deep = sorted(
            name
            for name, variable in self._variables.items()
            if variable.location == kind
            and self._has_depth(name)
            and (self.n_layer is None or self.n_layer > 1)
        )
        if deep:
            raise ValueError(
                f"variables {deep} still have a vertical dimension, and a feature column holds "
                f"one value per location. Choose a level first (`isel(layer=[0])`), or reduce the "
                f"depths yourself -- the surface, the bed and a depth-average are all reasonable "
                f"and this will not guess between them."
            )

    def _reduce_ragged(
        self, kind: str, group: FeatureCollection, reducer: Callable[..., Any] | None
    ) -> FeatureCollection:
        """Collapse a ragged variable **per run**, one value per location.

        A ragged variable is a flat array over every location's observations, so reducing it as a
        whole produces a single global scalar -- which pandas then broadcasts across every row.
        That is the H2 defect: the wrong answer arrives as a column of plausible numbers rather
        than as an error. Each location's own run has to be reduced between its CSR offsets.

        Args:
            kind: The location group being exported.
            group: That group's features.
            reducer: Callable applied to one run at a time. Required -- a ragged axis always has
                more than one observation in total, so there is always something to collapse.

        Returns:
            FeatureCollection: The group plus one column per variable located on it. A location
            with no observations gets ``NaN``, because it has no value -- ``0.0`` would be a
            reading nobody took.

        Raises:
            ValueError: ``reducer`` is ``None``.
        """
        if reducer is None:
            raise ValueError(
                f"the {self._axis.name!r} axis is ragged, so each location has its own run of "
                f"observations; pass `reducer=` (e.g. numpy.mean) to say how each run should be "
                f"collapsed into a single column."
            )
        offsets = self._axis.require_offsets()
        frame = group.copy()
        for name, variable in self._variables.items():
            # Unreachable for the same reason as the ragged writer's identical filter: a ragged
            # axis describes a specific list of locations, so `_check_variables` refuses one
            # alongside both groups, and a ragged dataset therefore has no other-kind variable to
            # skip. Kept because it mirrors the rectangular path and would be needed the moment
            # that invariant is relaxed.
            if variable.location != kind:  # pragma: no cover - see above
                continue
            values = _without_nodata(variable)
            column = [
                float("nan")
                if offsets[position + 1] == offsets[position]
                else reducer(values[offsets[position] : offsets[position + 1]])
                for position in range(len(group))
            ]
            frame[name] = column
        return FeatureCollection(frame)

    def to_dataframe(self, layout: str = "long") -> pd.DataFrame:
        """This dataset as a :class:`pandas.DataFrame`, in one of two layouts.

        Args:
            layout: ``"long"`` (the default) for one row per observation, or ``"wide"`` for one
                row per step and one column per location. When a dataset mixes depths -- a 3-D
                profile beside a 2-D surface reading -- the long frame carries **two row
                blocks**: layered variables at ``(step, layer)`` granularity with their real
                depths, and layer-less variables at ``(step)`` granularity with ``layer`` left
                ``NaN``. A surface reading is not repeated once per layer, because that would
                invent observations nobody took.

        Returns:
            pandas.DataFrame: The table. ``"long"`` carries ``name``, ``kind``, the axis under
            its own name, a ``layer`` column when the dataset has depth, and one column per
            variable. ``"wide"`` is indexed by the axis with one column per location, or a
            ``(variable, location)`` :class:`pandas.MultiIndex` when there is more than one
            variable.

        Raises:
            ValueError: ``layout`` is neither name, or ``"wide"`` was asked for on a dataset it
                cannot represent -- see :meth:`_wide_frame`.

        Examples:
            - The long layout is one row per observation, and holds every storage mode:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature import FeatureCollection
                >>> from pyramids.feature.series import (
                ...     SamplingDataset, SamplingVariable, SeriesAxis,
                ... )
                >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
                >>> gauges["name"] = ["gauge_a", "gauge_b"]
                >>> level = SamplingVariable(
                ...     name="waterlevel", location="station", shape=(2, 2),
                ...     _data=np.array([[0.0, 10.0], [1.0, 11.0]]),
                ... )
                >>> dataset = SamplingDataset(
                ...     stations=gauges, cross_sections=None,
                ...     variables={"waterlevel": level},
                ...     axis=SeriesAxis(values=np.arange(2.0), name="time"),
                ... )
                >>> frame = dataset.to_dataframe()
                >>> list(frame.columns)
                ['name', 'kind', 'time', 'waterlevel']
                >>> len(frame)
                4
                >>> frame[frame["name"] == "gauge_b"]["waterlevel"].tolist()
                [10.0, 11.0]

                ```
            - The wide layout mirrors the in-memory block:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature import FeatureCollection
                >>> from pyramids.feature.series import (
                ...     SamplingDataset, SamplingVariable, SeriesAxis,
                ... )
                >>> gauges = FeatureCollection.from_xyz([3.0, 4.0], [51.0, 52.0], crs=4326)
                >>> gauges["name"] = ["gauge_a", "gauge_b"]
                >>> level = SamplingVariable(
                ...     name="waterlevel", location="station", shape=(2, 2),
                ...     _data=np.array([[0.0, 10.0], [1.0, 11.0]]),
                ... )
                >>> dataset = SamplingDataset(
                ...     stations=gauges, cross_sections=None,
                ...     variables={"waterlevel": level},
                ...     axis=SeriesAxis(values=np.arange(2.0), name="time"),
                ... )
                >>> dataset.to_dataframe(layout="wide")["gauge_b"].tolist()
                [10.0, 11.0]

                ```
        """
        if layout not in ("long", "wide"):
            raise ValueError(
                f'layout must be "long" or "wide", got {layout!r}. "long" is one row per '
                f"observation and holds every storage mode; \"wide\" is one row per step with a "
                f"column per location."
            )
        if layout == "wide":
            return self._wide_frame()
        return self._long_frame()

    def _long_frame(self) -> pd.DataFrame:
        """One row per observation, across every location group.

        Built from the per-location accessors -- :meth:`axis_for`, :meth:`series_for`,
        :meth:`profile_for`, :meth:`layers_for` -- rather than from the raw blocks, so the
        storage-mode branches live in one place instead of being re-derived here. A ragged axis,
        an incomplete axis and ragged depth all fall out of those accessors already handling them.

        Returns:
            pandas.DataFrame: The table, with groups concatenated in ``LOCATIONS`` order.
        """
        frames = [
            self._long_rows_for(kind)
            for kind in LOCATIONS
            if self._group_of(kind) is not None
        ]
        present = [frame for frame in frames if frame is not None and not frame.empty]
        if not present:
            return pd.DataFrame(columns=["name", "kind", self._axis.name])
        return pd.concat(present, ignore_index=True)

    def _long_rows_for(self, kind: str) -> pd.DataFrame | None:
        """The long rows for one location group.

        Args:
            kind: The location kind to build rows for.

        Returns:
            pandas.DataFrame | None: The rows, or ``None`` when no variable sits on ``kind`` --
            a group with no values contributes no observations.
        """
        names = _group_names(self._group_of(kind))
        columns = [
            name
            for name, variable in self._variables.items()
            if variable.location == kind
        ]
        if not columns:
            return None
        blocks = [self._long_rows_at(kind, name, columns) for name in names]
        return pd.concat(blocks, ignore_index=True) if blocks else None

    def _long_rows_at(self, kind: str, name: str, columns: list[str]) -> pd.DataFrame:
        """The long rows for one location, grouped by each variable's own depth.

        The branch is **per variable**, not per dataset. Choosing it from the dataset's vertical
        mode and then indexing every variable as 3-D raised
        ``IndexError: too many indices for array`` for any variable without a layer axis -- and
        three legal shapes have one: a ragged axis with uniform layers (which the constructor's
        own refusal message prescribes), a `layer_coordinate` beside a plain
        ``(n_step, n_location)`` variable, and a 3-D profile sitting next to a 2-D surface
        reading. The long layout's docstring promises it "holds every storage mode", so this was a
        false guarantee rather than only a crash.

        A mixed dataset yields **two row blocks**, concatenated: layered variables at
        ``(step, layer)`` granularity with their real depths, and flat variables at ``(step)``
        granularity with ``layer`` left as ``NaN``. Repeating a surface reading once per layer
        would fabricate observations that were never taken, so it is not done.

        Args:
            kind: The location's kind.
            name: The location's name.
            columns: The variables on that kind.

        Returns:
            pandas.DataFrame: The rows for this location.
        """
        layered = [column for column in columns if self._has_depth(column)]
        flat = [column for column in columns if column not in layered]
        blocks = []
        if flat:
            blocks.append(self._flat_rows_at(kind, name, flat))
        if layered:
            blocks.append(self._layered_rows_at(kind, name, layered))
        # `pd.concat` unconditionally, rather than indexing `blocks[0]` for the single-block
        # case. The index could not actually fire -- the caller only passes a non-empty
        # `columns`, and every column lands in exactly one of the two lists -- but that
        # guarantee lives in a different method, and an unguarded index that depends on a
        # caller's invariant is how the invariant quietly stops holding.
        frame = pd.concat(blocks, ignore_index=True)
        frame.insert(0, "kind", kind)
        frame.insert(0, "name", name)
        return frame

    def _has_depth(self, column: str) -> bool:
        """Whether one variable actually carries a vertical axis.

        Args:
            column: The variable name.

        Returns:
            bool: ``True`` when the variable has a layer axis -- rank above 2 for uniform depth,
            or any rank under ragged depth, where the layers are folded into the last axis.
        """
        variable = self._variables[column]
        if self._ragged_layers is not None:
            return True
        if self.n_layer is None:
            return False
        if self._axis.layout == RAGGED:
            # A ragged axis folds locations into a flat observation dimension, so a layered
            # variable is `(total_obs, n_layer)` -- rank 2, with the layers in the LAST axis.
            # Testing `rank > 2` alone misses it, which is the shape the constructor's own
            # refusal message prescribes.
            return len(variable.shape) > 1 and int(variable.shape[-1]) == self.n_layer
        return len(variable.shape) > 2

    def _flat_rows_at(self, kind: str, name: str, columns: list[str]) -> pd.DataFrame:
        """One row per step for variables with no vertical axis.

        Args:
            kind: The location's kind.
            name: The location's name.
            columns: The layer-less variables.

        Returns:
            pandas.DataFrame: ``n_step`` rows. A ``layer`` column of ``NaN`` is added only when
            the dataset has depths at all, so a purely 2-D dataset's frame stays free of it.
        """
        steps = np.asarray(self.axis_for(name, kind=kind))
        frame = pd.DataFrame({self._axis.name: steps})
        for column in columns:
            frame[column] = _mask_frame_sentinel(
                self._variables[column], self.series_for(name, column, kind=kind)
            )
        if self.n_layer is not None or self._ragged_layers is not None:
            frame["layer"] = np.nan
        return frame

    def _layered_rows_at(
        self, kind: str, name: str, columns: list[str]
    ) -> pd.DataFrame:
        """One row per (step, layer) for variables that carry a vertical axis.

        Args:
            kind: The location's kind.
            name: The location's name.
            columns: The layered variables.

        Returns:
            pandas.DataFrame: ``n_step * n_layer`` rows for this location, with its real depths.
        """
        steps = np.asarray(self.axis_for(name, kind=kind))
        depths = np.asarray(self.layers_for(name, kind=kind))
        _, position = self._location_index(name, kind)
        frame = pd.DataFrame(
            {
                self._axis.name: np.repeat(steps, len(depths)),
                "layer": np.tile(depths, len(steps)),
            }
        )
        for column in columns:
            frame[column] = self._profile_at(column, position, kind, name).reshape(-1)
        return frame

    def _profile_at(
        self, column: str, position: int, kind: str, name: str
    ) -> np.ndarray:
        """One location's ``(n_step, n_layer)`` block, in either depth mode.

        The two modes store depth differently and only the ragged one has an accessor:
        ``profile_for`` slices a location's layer run out of the folded layer dimension, and it
        refuses a uniform dataset by design. A uniform 3-D variable is indexed directly instead.

        Args:
            column: The variable name.
            position: The location's row position in its group.
            kind: The location's kind.
            name: The location's name, for the ragged accessor.

        Returns:
            numpy.ndarray: ``(n_step, n_layer)`` for that location.
        """
        if self._ragged_layers is not None:
            return _mask_frame_sentinel(
                self._variables[column], self.profile_for(name, column, kind=kind)
            )
        if self._axis.layout == RAGGED:
            # `(total_obs, n_layer)`: `series_for` already slices this location's observation run
            # and leaves the layer axis intact, so the run IS the profile.
            return _mask_frame_sentinel(
                self._variables[column], self.series_for(name, column, kind=kind)
            )
        return _mask_frame_sentinel(
            self._variables[column],
            np.asarray(self._variables[column].data)[:, position, :],
        )

    def _wide_frame(self) -> pd.DataFrame:
        """One row per step, one column per location.

        Returns:
            pandas.DataFrame: Indexed by the axis. Columns are location names for a single
            variable, or a ``(variable, location)`` MultiIndex for several.

        Raises:
            ValueError: The dataset is in a mode a wide table cannot represent -- a ragged or
                per-location axis (where step ``i`` is not the same instant for every location),
                ragged depth (where a column cannot also hold a varying number of layers), or
                more than one location group (where two kinds may share a name and the columns
                would collide). Each refusal names ``layout="long"``, which does hold them.
        """
        reason = self._wide_obstacle()
        if reason is not None:
            raise ValueError(
                f'a wide frame cannot represent this dataset: {reason}. Use layout="long", '
                f"which is one row per observation and holds every storage mode."
            )
        kind = next(kind for kind in LOCATIONS if self._group_of(kind) is not None)
        names = _group_names(self._group_of(kind))
        index = pd.Index(np.asarray(self._axis.values), name=self._axis.name)
        columns = {
            name: _drop_single_level(_without_nodata(variable))
            for name, variable in self._variables.items()
            if variable.location == kind
        }
        if len(columns) == 1:
            values = next(iter(columns.values()))
            return pd.DataFrame(values, index=index, columns=names)
        return pd.concat(
            {
                variable: pd.DataFrame(values, index=index, columns=names)
                for variable, values in columns.items()
            },
            axis=1,
        )

    def _wide_obstacle(self) -> str | None:
        """Why a wide frame is impossible for this dataset, or ``None`` when it is possible.

        Returns:
            str | None: A clause naming the obstacle, for the refusal message.
        """
        groups = [kind for kind in LOCATIONS if self._group_of(kind) is not None]
        obstacle = None
        if self._axis.layout == RAGGED:
            obstacle = (
                f"the {self._axis.name!r} axis is ragged, so each location has its own run of "
                f"observations and there is no shared row to key on"
            )
        elif self._axis.layout == INCOMPLETE:
            obstacle = (
                f"the {self._axis.name!r} axis is per-location, so step i is a different instant "
                f"for each location and one index would describe none of them"
            )
        elif self._ragged_layers is not None:
            obstacle = (
                "this dataset's depth is ragged, so a column per location cannot also hold a "
                "varying number of layers"
            )
        elif self.n_layer is not None and self.n_layer > 1:
            # `> 1`, matching the CF writer's and the reducer's rule. A single level IS one value
            # per (step, location) cell, so refusing it produced the self-refuting message "this
            # dataset has 1 vertical layers" and rejected the result of `isel(layer=[0])` -- the
            # very escape the other two paths prescribe. Third place this same rule was needed;
            # the first two learned it separately.
            obstacle = (
                f"this dataset has {self.n_layer} vertical layers, so a single value per "
                f"(step, location) cell does not exist"
            )
        elif len(groups) > 1:
            obstacle = (
                f"this dataset carries {groups}, and two kinds may share a name, so the columns "
                f"would collide"
            )
        return obstacle

    def to_crs(self, crs: Any) -> SamplingDataset:
        """Reproject every location group to another CRS.

        Horizontal only: both vertical coordinates, the variables, the axis and the global
        attributes are carried through untouched. Reprojecting is not a reason to lose the depths,
        which is what an earlier hand-written field list did.

        Position moves; the measured values do not. A water level in metres is not a spatial
        quantity, so reprojecting must leave it byte-identical -- and both groups move together,
        or they would end up in different spaces.

        Args:
            crs: Target CRS -- an EPSG code, WKT, or anything
                :meth:`geopandas.GeoDataFrame.to_crs` accepts.

        Returns:
            SamplingDataset: The reprojected dataset, with the same variables.

        Examples:
            - Geometry moves; the measured values do not:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> moved = dataset.to_crs(3857)
                >>> moved.epsg
                3857
                >>> moved["waterlevel"].data[0].tolist()
                [0.0, 10.0, 20.0]
                >>> round(float(moved.stations.geometry.x.iloc[0]))
                333958

                ```
        """
        moved = {
            kind: (None if group is None else FeatureCollection(group.to_crs(crs)))
            for kind, group in self._groups().items()
        }
        present = next(group for group in moved.values() if group is not None)
        return self._rebuild(
            **{_group_keyword(kind): group for kind, group in moved.items()},
            crs_wkt=_as_wkt(present.crs),
        )

    def reduce(
        self, how: Callable[..., Any] = np.mean, kind: str | None = None
    ) -> FeatureCollection:
        """Collapse the axis to one value per location.

        A thin alias for :meth:`to_feature_collection` with the reducer first, for the common
        "give me the mean per gauge" call.

        On a **ragged** axis each location is reduced over its OWN run of observations, between
        its own offsets -- not over the flat array, which would give every location the same
        global value. A location with no observations reduces to ``NaN``, because it has no
        value; ``0.0`` would be a reading nobody took.

        A variable's **nodata sentinel is excluded** before reducing, so a fill value never comes
        back as an answer -- a gauge read entirely outside its raster reduces to ``NaN``, not to
        the sentinel. With a sentinel somewhere in the middle, ``numpy.mean`` therefore gives
        ``NaN`` (part of the series was never measured, so its mean is unknown) and
        ``numpy.nanmean`` gives the mean of what survived. The one exception is a variable whose
        values cannot hold ``NaN`` at all -- a string-valued flag, say -- where there is nothing
        safe to substitute and the values pass through untouched.

        Args:
            how: The reduction, applied along the axis. Defaults to :func:`numpy.mean`. Required
                on a ragged axis, where there is no single-step case to fall back on.
            kind: Which group to reduce. Optional when only one is present.

        Returns:
            FeatureCollection: One row per location, one column per variable.

        Raises:
            ValueError: The axis is ragged and ``how`` is ``None``; or the variables still carry
                more than one vertical level. A feature column holds one value per location, and
                the surface, the bed and a depth-average are all defensible collapses -- this
                will not guess between them. Choose a level with ``isel(layer=[i])`` first, or
                read profiles with :meth:`profile_for`.

        Examples:
            - The mean per gauge, as a vector layer:
                ```python
            >>> import numpy as np
            >>> from pyramids.feature import FeatureCollection
            >>> from pyramids.feature.series import SamplingDataset, SamplingVariable, SeriesAxis
            >>> gauges = FeatureCollection.from_xyz([3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326)
            >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
            >>> level = SamplingVariable(
            ...     name="waterlevel", location="station", shape=(4, 3), units="m",
            ...     _data=np.array([[0.0, 10.0, 20.0], [1.0, 11.0, 21.0],
            ...                     [2.0, 12.0, 22.0], [3.0, 13.0, 23.0]]),
            ... )
            >>> dataset = SamplingDataset(
            ...     stations=gauges, cross_sections=None, variables={"waterlevel": level},
            ...     axis=SeriesAxis(values=np.arange(4.0)), crs_wkt=gauges.crs.to_wkt(),
            ... )
                >>> dataset.reduce()["waterlevel"].tolist()
                [1.5, 11.5, 21.5]

                ```
            - On a ragged axis, each gauge is reduced over its own run -- runs of 2, 3 and 1:
                ```python
                >>> import numpy as np
                >>> from pyramids.feature import FeatureCollection
                >>> from pyramids.feature.series import (
                ...     SamplingDataset, SamplingVariable, SeriesAxis,
                ... )
                >>> gauges = FeatureCollection.from_xyz(
                ...     [3.0, 4.0, 5.0], [51.0, 52.0, 53.0], crs=4326
                ... )
                >>> gauges["name"] = ["gauge_a", "gauge_b", "gauge_c"]
                >>> level = SamplingVariable(
                ...     name="waterlevel", location="station", shape=(6,),
                ...     _data=np.array([0.0, 1.0, 10.0, 11.0, 12.0, 100.0]),
                ... )
                >>> dataset = SamplingDataset(
                ...     stations=gauges, cross_sections=None,
                ...     variables={"waterlevel": level},
                ...     axis=SeriesAxis(values=np.arange(6.0), counts=np.array([2, 3, 1])),
                ...     crs_wkt=gauges.crs.to_wkt(),
                ... )
                >>> dataset.reduce()["waterlevel"].tolist()
                [0.5, 11.0, 100.0]

                ```
        """
        return self.to_feature_collection(kind=kind, reducer=how)


def _drop_single_level(values: np.ndarray) -> np.ndarray:
    """Collapse a ``(n_step, n_location, 1)`` block to ``(n_step, n_location)``.

    A length-1 layer axis carries no information, and pandas refuses a 3-D block outright
    ("Must pass 2-d input"). This is the **third** place the single-level rule was needed -- the
    CF writer's ``_flatten_single_level`` and the reducer's ``_as_column`` are the other two, and
    each was added separately after its own path broke. Worth noting rather than hiding: the
    first fix should have enumerated every consumer of "has a vertical dimension".

    Args:
        values: The variable's values.

    Returns:
        numpy.ndarray: ``values`` with a trailing length-1 axis removed, otherwise unchanged. A
        longer layer axis is left alone; ``_wide_obstacle`` refuses it upstream.
    """
    squeezed = values
    if values.ndim == 3 and values.shape[2] == 1:
        squeezed = values[:, :, 0]
    return squeezed


def _mask_frame_sentinel(variable: SamplingVariable, values: np.ndarray) -> np.ndarray:
    """``values`` -- a slice already taken from ``variable`` -- with its sentinel set to NaN.

    `_without_nodata` masks a WHOLE variable, which is what the reducers need. The frame builders
    work on slices already taken for one location, so they need the same rule applied to the
    slice. Both exist for one reason: declaring a sentinel only labels it, and an exporter that
    reads the array raw hands it on as a reading.

    Measured before this was wired in, on a series carrying `nodata=2147483648.0`:

        to_dataframe()               -> [1.0, 2147483648.0, 3.0, ...]
        to_dataframe(layout="wide")  -> [1.0, 2147483648.0, 3.0]
        reduce(how=np.mean)          -> [nan, 3.0]          # correct

    So the sentinel reached a CSV or a plot as a measurement from the two accessors most likely
    to be exported, while the reducer next door excluded it.

    Args:
        variable: The variable the slice came from, for its declared sentinel.
        values: The slice.

    Returns:
        numpy.ndarray: The slice with sentinel cells set to NaN; unchanged when the variable
        declares no sentinel or the values cannot hold NaN (a string column).
    """
    result = np.asarray(values)
    if variable.nodata is not None:
        try:
            masked = result.astype("float64", copy=True)
            with np.errstate(invalid="ignore"):
                masked[masked == float(variable.nodata)] = np.nan
            result = masked
        except (TypeError, ValueError):
            result = np.asarray(values)
    return result


def _without_nodata(variable: SamplingVariable) -> np.ndarray:
    """A variable's values with its nodata sentinel replaced by ``NaN``.

    Declaring a sentinel only labels it; a reducer still has to leave it out. Without this,
    reducing a location that read entirely outside its raster returned the sentinel itself as the
    answer -- measured as a gauge "mean" of 2147483648.0, a fill value presented as a
    measurement. An all-sentinel location now reduces to ``NaN``, which is the answer the ragged
    reducer already gives for a location that logged nothing.

    Args:
        variable: The variable to read.

    Returns:
        numpy.ndarray: The values as ``float64`` with sentinels as ``NaN``; or the values
        unchanged when no sentinel is declared, or when they cannot hold ``NaN`` (an integer or
        string array that was never cast), in which case there is nothing safe to substitute.
    """
    values = np.asarray(variable.data)
    if variable.nodata is None:
        return values
    try:
        masked = values.astype("float64", copy=True)
    except (TypeError, ValueError):
        return values
    masked[values == variable.nodata] = np.nan
    return masked


def _as_column(values: Any) -> Any:
    """Flatten a single-level result to one value per location.

    Collapsing a ``(n_step, n_location, 1)`` variable along the axis leaves ``(n_location, 1)``,
    which pandas refuses with "Expected a 1D array". A length-1 layer axis carries no information,
    so it is dropped here rather than making every caller squeeze first.

    Args:
        values: The collapsed values.

    Returns:
        Any: ``values`` with a trailing length-1 axis removed, otherwise unchanged.
    """
    column = values
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        column = array[:, 0]
    return column


def _first_step(data: np.ndarray) -> Any:
    """The only step of a one-step series.

    Args:
        data: A ``(1, n_location)`` array.

    Returns:
        Any: The single row, one value per location.
    """
    return data[0]


def _along_axis(reducer: Callable[..., Any]) -> Callable[[np.ndarray], Any]:
    """Bind a reducer to the series axis.

    Returning a single-argument callable lets the caller pick the collapse **once**, outside the
    per-variable loop, as a value that is never ``None`` -- so the "reducer required" refusal is
    expressed in the types rather than re-tested on every iteration.

    Args:
        reducer: A callable taking ``(data, axis=...)``, e.g. :func:`numpy.mean`.

    Returns:
        Callable[[numpy.ndarray], Any]: The bound reduction.
    """
    return lambda data: reducer(data, axis=0)


def _select_layers(
    coordinate: LayerCoordinate | None, layer_positions: np.ndarray | None
) -> LayerCoordinate | None:
    """The vertical coordinate restricted to the selected layers.

    Rebuilt rather than mutated: :class:`~pyramids.base.vertical.LayerCoordinate` is frozen, and
    its other fields (``standard_name``, ``units``, ``positive``, ``name``) must survive the slice
    or the remaining depths lose their meaning.

    Args:
        coordinate: The coordinate, or ``None`` for a 2-D dataset.
        layer_positions: Positions to keep, or ``None`` to keep all.

    Returns:
        LayerCoordinate | None: The restricted coordinate, unchanged when nothing was selected.
    """
    if coordinate is None or layer_positions is None:
        selected = coordinate
    else:
        selected = LayerCoordinate(
            values=np.asarray(coordinate.values)[layer_positions],
            standard_name=coordinate.standard_name,
            units=coordinate.units,
            positive=coordinate.positive,
            name=coordinate.name,
        )
    return selected


def _selected_shape(
    shape: tuple[int, ...],
    axis_positions: np.ndarray | None,
    location_positions: np.ndarray | None,
    layer_positions: np.ndarray | None,
    location_applies: bool,
    series_runs: np.ndarray | None = None,
    depth_runs: np.ndarray | None = None,
) -> tuple[int, ...]:
    """The shape a selection leaves, for a variable that carries no values to measure.

    Args:
        shape: The variable's declared shape.
        axis_positions: Axis positions kept, or ``None`` for all.
        location_positions: Location positions kept, or ``None`` for all.
        layer_positions: Vertical positions kept, or ``None`` for all.
        location_applies: Whether the location selection applies to this variable's kind.

    Returns:
        tuple[int, ...]: The selected shape, with each selected extent substituted.
    """
    sizes = list(shape)
    if axis_positions is not None and sizes:
        sizes[0] = int(np.asarray(axis_positions).size)
    if series_runs is not None and sizes:
        sizes[0] = int(np.asarray(series_runs).size)
    if location_positions is not None and location_applies and len(sizes) > 1:
        sizes[1] = int(np.asarray(location_positions).size)
    if depth_runs is not None and sizes:
        sizes[-1] = int(np.asarray(depth_runs).size)
    if layer_positions is not None and len(sizes) > 2:
        sizes[2] = int(np.asarray(layer_positions).size)
    return tuple(sizes)


def _slice_values(
    values: Any,
    axis_positions: np.ndarray | None,
    location_positions: np.ndarray | None,
    layer_positions: np.ndarray | None,
    series_runs: np.ndarray | None,
    depth_runs: np.ndarray | None,
    location_applies: bool,
) -> Any:
    """Apply one selection to one array, in the order the dimensions sit in.

    Factored out because ``data`` and ``active`` must be sliced **identically** -- they were two
    copies of the same six-branch sequence, and an invariant exists specifically to catch an
    ``active`` mask whose shape has drifted from its data.

    Args:
        values: The array to slice, or ``None``.
        axis_positions: Step positions to keep, or ``None``.
        location_positions: Location columns to keep, or ``None``.
        layer_positions: Vertical positions to keep (uniform 3-D), or ``None``.
        series_runs: Flat observation indices to keep (ragged axis), or ``None``.
        depth_runs: Flat layer indices to keep (ragged depth), or ``None``.
        location_applies: Whether a location selection applies to this array at all.

    Returns:
        Any: The sliced array, or ``None`` when ``values`` was ``None``.
    """
    if values is None:
        return None
    sliced = np.asarray(values)
    if series_runs is not None:
        sliced = sliced[series_runs]
    elif axis_positions is not None:
        sliced = sliced[axis_positions]
    if location_positions is not None and location_applies and sliced.ndim > 1:
        sliced = sliced[:, location_positions]
    if depth_runs is not None and sliced.ndim > 1:
        sliced = sliced[..., depth_runs]
    if layer_positions is not None and sliced.ndim > 2:
        sliced = sliced[:, :, layer_positions]
    return sliced


def _runs_for(offsets: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """The flat indices covered by the CSR runs at ``positions``, in that order.

    Args:
        offsets: CSR offsets, ``n_location + 1`` long.
        positions: The locations whose runs to gather, in the caller's order.

    Returns:
        numpy.ndarray: The flat indices, concatenated in the order ``positions`` gives. Empty when
        every selected run is empty, which is a real state -- a location can log nothing.
    """
    pieces = [
        np.arange(
            int(offsets[int(position)]), int(offsets[int(position) + 1]), dtype="int64"
        )
        for position in np.asarray(positions).ravel()
    ]
    return np.concatenate(pieces) if pieces else np.asarray([], dtype="int64")


def _series_runs(
    axis: SeriesAxis, location_positions: np.ndarray | None, kind: str | None
) -> np.ndarray | None:
    """Flat observation indices for a location selection on a ragged axis.

    Args:
        axis: The dataset's axis.
        location_positions: The locations being kept, or ``None``.
        kind: The group they belong to, or ``None``.

    Returns:
        numpy.ndarray | None: The indices, or ``None`` when the axis is not ragged or no location
        selection is being made -- in which case the ordinary column slice applies.
    """
    if axis.layout != RAGGED or location_positions is None or kind is None:
        return None
    return _runs_for(axis.require_offsets(), location_positions)


def _layer_runs(
    layers: RaggedLayers | None, location_positions: np.ndarray | None, kind: str | None
) -> np.ndarray | None:
    """Flat layer indices for a location selection under ragged depth.

    Args:
        layers: The dataset's ragged layering, or ``None``.
        location_positions: The locations being kept, or ``None``.
        kind: The group they belong to, or ``None``.

    Returns:
        numpy.ndarray | None: The indices, or ``None`` when depth is not ragged or no location
        selection is being made.
    """
    if layers is None or location_positions is None or kind is None:
        return None
    return _runs_for(layers.offsets, location_positions)


def _select_ragged_layers(
    layers: RaggedLayers | None, location_positions: np.ndarray | None, kind: str | None
) -> RaggedLayers | None:
    """The ragged layering restricted to the selected locations.

    The depths have to be subset alongside the values. Dropping this -- which is what happened
    before -- left the selection's columns labelled by the ORIGINAL layering, so ``layers_for``
    either raised or returned another location's depths.

    Args:
        layers: The dataset's ragged layering, or ``None``.
        location_positions: The locations being kept, or ``None`` to keep all.
        kind: The group they belong to, or ``None``.

    Returns:
        RaggedLayers | None: The subset layering, or the original when nothing was selected.
    """
    if layers is None or location_positions is None or kind is None:
        return layers
    positions = np.asarray(location_positions).ravel()
    return RaggedLayers(
        values=np.asarray(layers.values)[_runs_for(layers.offsets, positions)],
        counts=np.asarray(layers.counts)[positions],
        standard_name=layers.standard_name,
        units=layers.units,
        positive=layers.positive,
        name=layers.name,
    )


def _select_axis(
    axis: SeriesAxis,
    axis_positions: np.ndarray | None,
    location_positions: np.ndarray | None,
    kind: str | None,
) -> SeriesAxis:
    """The axis restricted to the selected steps and locations, in its own layout.

    Each layout subsets differently, which is why this is one function rather than a line in
    ``_subset``:

    - **orthogonal** (1-D, shared): steps slice the values; a location selection changes nothing,
      because every location reads the same axis.
    - **incomplete** (2-D, per-location rows): steps slice the LAST axis and a location selection
      drops whole rows. Slicing axis 0 by step positions -- the previous behaviour -- silently
      reinterpreted locations as steps.
    - **ragged** (flat + counts): a location selection takes whole runs and keeps the matching
      counts, so the result is still a valid CSR structure.

    Args:
        axis: The axis to subset.
        axis_positions: Step positions to keep, or ``None`` for all.
        location_positions: Location positions to keep, or ``None`` for all.
        kind: The group ``location_positions`` applies to, or ``None``.

    Returns:
        SeriesAxis: The subset axis, with its layout preserved.
    """
    values = np.asarray(axis.values)
    counts = None if axis.counts is None else np.asarray(axis.counts)
    if axis.layout == RAGGED and location_positions is not None and kind is not None:
        positions = np.asarray(location_positions).ravel()
        values = values[_runs_for(axis.require_offsets(), positions)]
        counts = counts[positions] if counts is not None else None
    elif axis.layout == INCOMPLETE:
        if location_positions is not None and kind is not None:
            values = values[np.asarray(location_positions).ravel()]
        if axis_positions is not None:
            values = values[:, axis_positions]
    elif axis_positions is not None:
        values = values[axis_positions]
    return SeriesAxis(values=values, name=axis.name, counts=counts)


def _select_variable(
    variable: SamplingVariable,
    axis_positions: np.ndarray | None,
    location_positions: np.ndarray | None,
    kind: str | None,
    layer_positions: np.ndarray | None = None,
    series_runs: np.ndarray | None = None,
    depth_runs: np.ndarray | None = None,
) -> SamplingVariable:
    """A variable restricted to the selected axis steps and locations.

    ``shape`` is recomputed rather than carried over, because it is part of the contract the
    dataset's invariants check -- a stale shape would make the next construction refuse a dataset
    that is actually consistent, or accept one that is not.

    Args:
        variable: The variable to subset.
        axis_positions: Axis positions to keep, or ``None`` for all.
        location_positions: Location positions to keep, or ``None`` for all.
        kind: The kind ``location_positions`` applies to, or ``None``.
        layer_positions: Vertical positions to keep, or ``None`` for all.
        series_runs: Flat observation indices to keep on a **ragged axis**, where locations are
            folded into one observation dimension, so a location selection is a run selection on
            axis 0 rather than a column selection on axis 1.
        depth_runs: Flat layer indices to keep under **ragged depth**, where locations are folded
            into the layer dimension, so a location selection slices the LAST axis.

    Returns:
        SamplingVariable: The subset variable, with ``shape`` and ``active`` updated to match.
    """
    applies = variable.location == kind
    data = _slice_values(
        variable.data,
        axis_positions,
        location_positions,
        layer_positions,
        series_runs if applies else None,
        depth_runs if applies else None,
        applies,
    )
    active = _slice_values(
        variable.active,
        axis_positions,
        location_positions,
        layer_positions,
        series_runs if applies else None,
        depth_runs if applies else None,
        applies,
    )
    if data is None:
        # A metadata-only variable (no data, no loader) still has to have its SHAPE follow the
        # selection, or the subset violates its own axis invariant and the constructor refuses a
        # dataset that is actually consistent. Measured: slicing the axis to 2 steps left the
        # variable claiming 5 and `_subset` raised "has 5 steps but the 'time' axis has 2".
        shape = _selected_shape(
            variable.shape,
            axis_positions,
            location_positions,
            layer_positions,
            applies,
            series_runs if applies else None,
            depth_runs if applies else None,
        )
    else:
        shape = tuple(int(size) for size in np.asarray(data).shape)
    return SamplingVariable(
        name=variable.name,
        location=variable.location,
        shape=shape,
        attributes=dict(variable.attributes),
        units=variable.units,
        standard_name=variable.standard_name,
        nodata=variable.nodata,
        dimensions=variable.dimensions,
        active=active,
        _data=data,
        _dtype=variable._dtype,
        _source_path=variable._source_path,
    )
