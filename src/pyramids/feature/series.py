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
from typing import Any

import numpy as np
from pyproj import CRS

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
LOCATIONS = (STATION, CROSS_SECTION)


@dataclass
class SeriesAxis:
    """The axis a :class:`SamplingVariable`'s values run along.

    Its own type rather than a bare array plus a name, so the axis can grow the per-location
    ragged forms CF defines without the dataset constructor sprouting three more parameters.

    ``name`` defaults to ``"time"`` because that is the common case, but the axis is **not**
    required to be time. A single :class:`~pyramids.dataset.Dataset` has no time at all -- its
    leading axis is bands -- so naming the parameter ``time`` would force a breaking rename the
    moment a raster becomes a producer.

    Attributes:
        values: The coordinate values, one per step.
        name: What the axis is, e.g. ``"time"`` or ``"band"``.

    Example:
        >>> import numpy as np
        >>> from pyramids.feature.series import SeriesAxis
        >>> axis = SeriesAxis(values=np.arange(3.0))
        >>> axis.name, len(axis)
        ('time', 3)
    """

    values: np.ndarray
    name: str = "time"

    def __len__(self) -> int:
        """Number of steps on the axis.

        Returns:
            int: The axis length.
        """
        return int(np.asarray(self.values).shape[0])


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
        location: Which group this indexes -- ``"station"`` or ``"cross_section"``.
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


def _epsg_or_wkt(crs: Any) -> Any:
    """A comparable identity for a CRS -- its EPSG code when it has one, else its WKT.

    Comparing WKT strings alone reports a difference between two spellings of the same CRS, which
    would make the agreement check fire on a false positive. Comparing EPSG codes alone cannot
    handle a CRS that has none. This prefers the code and falls back to the text.

    Args:
        crs: A WKT string or a CRS object.

    Returns:
        Any: The EPSG code, or the WKT when there is no code.
    """
    code = _epsg_of(crs)
    return _as_wkt(crs) if code is None else code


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
        axis: SeriesAxis,
        global_attributes: dict[str, Any] | None = None,
        crs_wkt: str | None = None,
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
            file_name: Source path, for provenance.

        Raises:
            ValueError: Both location groups are ``None``; or a group lacks its ``name`` column; or
                a variable's ``location`` is not one of ``"station"`` / ``"cross_section"``; or it
                names an absent group; or its leading extent disagrees with the axis length; or its
                location extent disagrees with that group's size; or an ``active`` mask does not
                match its variable's shape; or the two groups' CRSs disagree with each other or
                with ``crs_wkt``.
        """
        self._check_groups_present(stations, cross_sections)
        self._check_named(stations, STATION)
        self._check_named(cross_sections, CROSS_SECTION)
        resolved_crs = self._resolve_crs(stations, cross_sections, crs_wkt)
        sizes = {
            STATION: _group_size(stations),
            CROSS_SECTION: _group_size(cross_sections),
        }
        present = {
            STATION: stations is not None,
            CROSS_SECTION: cross_sections is not None,
        }
        self._check_variables(variables, axis, sizes, present)
        self._stations = stations
        self._cross_sections = cross_sections
        self._variables = dict(variables)
        self._axis = axis
        self._global_attributes = dict(global_attributes or {})
        self._crs_wkt = resolved_crs
        self._file_name = file_name

    @staticmethod
    def _check_groups_present(
        stations: FeatureCollection | None, cross_sections: FeatureCollection | None
    ) -> None:
        """Refuse a dataset with no locations at all.

        With neither group there is nowhere for a value to live, so every variable would be
        unsatisfiable and the object could only ever be empty.

        Args:
            stations: The station group, or ``None``.
            cross_sections: The cross-section group, or ``None``.

        Raises:
            ValueError: Both are ``None``.
        """
        if stations is None and cross_sections is None:
            raise ValueError(
                "a SamplingDataset needs at least one location group: both `stations` and "
                "`cross_sections` are None, so there is nowhere for a value to live."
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
        stations: FeatureCollection | None,
        cross_sections: FeatureCollection | None,
        crs_wkt: str | None,
    ) -> str | None:
        """Settle one CRS for the dataset, refusing disagreement.

        Three sources can carry a CRS -- each group and ``crs_wkt`` -- so one has to be
        authoritative. ``crs_wkt`` is, because a file has one CRS and two groups read out of it
        cannot legitimately differ. Letting them differ would mean a later ``to_crs`` moved one
        group and not the other.

        Args:
            stations: The station group, or ``None``.
            cross_sections: The cross-section group, or ``None``.
            crs_wkt: The declared CRS, or ``None`` to adopt the groups'.

        Returns:
            str | None: The resolved CRS as WKT, or ``None`` when nothing declares one.

        Raises:
            ValueError: Two sources declare different CRSs.
        """
        declared: list[tuple[str, Any]] = []
        if crs_wkt is not None:
            declared.append(("crs_wkt", crs_wkt))
        for kind, group in ((STATION, stations), (CROSS_SECTION, cross_sections)):
            if group is not None and group.crs is not None:
                declared.append((kind, group.crs))
        epsgs = {name: _epsg_or_wkt(value) for name, value in declared}
        distinct = set(epsgs.values())
        if len(distinct) > 1:
            raise ValueError(
                f"the CRSs disagree, so one of them would be silently wrong: {epsgs}. A file has "
                f"one CRS; pass `crs_wkt=` and make both groups match it."
            )
        resolved = None if not declared else _as_wkt(declared[0][1])
        return resolved

    @staticmethod
    def _check_variables(
        variables: dict[str, SamplingVariable],
        axis: SeriesAxis,
        sizes: dict[str, int],
        present: dict[str, bool],
    ) -> None:
        """Refuse variables that cannot describe the locations they claim.

        Args:
            variables: The variables, by name.
            axis: The shared series axis.
            sizes: Row count per location kind.
            present: Whether each location kind has a group.

        Raises:
            ValueError: A variable's ``location`` is unknown or absent, its leading extent
                disagrees with the axis, its location extent disagrees with the group, or its
                ``active`` mask does not match its shape.
        """
        n_axis = len(axis)
        for name, variable in variables.items():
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
            if variable.shape[0] != n_axis:
                raise ValueError(
                    f"variable {name!r} has {variable.shape[0]} steps but the {axis.name!r} axis "
                    f"has {n_axis}; every slice of it would be misaligned."
                )
            expected = sizes[variable.location]
            if len(variable.shape) < 2 or variable.shape[1] != expected:
                raise ValueError(
                    f"variable {name!r} covers {variable.shape[1] if len(variable.shape) > 1 else 0} "
                    f"{variable.location}s but the dataset has {expected}; the values would be "
                    f"attributed to the wrong location."
                )
            if variable.active is not None and tuple(variable.active.shape) != tuple(
                variable.shape
            ):
                raise ValueError(
                    f"variable {name!r} has an `active` mask of shape "
                    f"{tuple(variable.active.shape)} but data of shape {tuple(variable.shape)}; "
                    f"it would blank the wrong elements."
                )

    @property
    def stations(self) -> FeatureCollection | None:
        """The point station group, or ``None``."""
        return self._stations

    @property
    def cross_sections(self) -> FeatureCollection | None:
        """The polyline cross-section group, or ``None``."""
        return self._cross_sections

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
    def station_names(self) -> list[str]:
        """Station names, in row order."""
        return _group_names(self._stations)

    @property
    def section_names(self) -> list[str]:
        """Cross-section names, in row order."""
        return _group_names(self._cross_sections)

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
        """The dataset CRS as an EPSG code, or ``None`` when it has none or is not an EPSG CRS."""
        code = None if self._crs_wkt is None else _epsg_of(self._crs_wkt)
        return code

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
