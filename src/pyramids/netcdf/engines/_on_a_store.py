"""The engines of a whole NetCDF store, `nc.spatial` and its neighbours (#2161).

A store has all the engines of a raster and no cells of its own: its variables hold them. So a
method of an engine does one of three things on a store:

* it changes the data or the grid, and works on every variable, as `nc.spatial.crop` does;
* it is about the store, its file or its grid, as `nc.io.to_file` and `nc.cell.xy` are;
* it gives one array, table or file, as `nc.terrain.slope` does. Then it needs one variable, and
  says so.

The last is what a method does unless its class here says otherwise. So a new one cannot fail on a
store with an error from the inside, or answer with an empty table.

A variable has the engines of a raster, and nothing here is in their way.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from pyramids.base._array_ops import KEEP_NO_DATA
from pyramids.base._cf_history import stamps_history
from pyramids.base._domain import _DERIVE_NO_DATA
from pyramids.base._resampling import DEFAULT_RESAMPLING
from pyramids.base._stacklevel import _caller_stacklevel
from pyramids.dataset.engines.bands import _Bands
from pyramids.dataset.engines.cell import _Cell
from pyramids.dataset.engines.cog import _COG
from pyramids.dataset.engines.georef import _Georef
from pyramids.dataset.engines.spatial import _Spatial
from pyramids.dataset.engines.terrain import _Terrain
from pyramids.dataset.engines.vectorize import _Vector
from pyramids.netcdf._mdim import open_mdarray
from pyramids.netcdf.cf import write_single_attr
from pyramids.netcdf.engines._along_dim import (
    _Holds,
    _read_no_data,
    _Rebuilt,
    _rebuilt_container,
)
from pyramids.netcdf.engines.variables import (
    _forget_the_old_no_data,
    _write_no_data_of_variables,
)
from pyramids.netcdf.netcdf import (
    _is_netcdf_write,
    _NetCDFAnalysis,
    _NetCDFGlyph,
    _NetCDFIO,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd
    from osgeo import gdal

    from pyramids.base._bbox import Bbox
    from pyramids.dataset import Dataset
    from pyramids.netcdf import NetCDFBase

_E = TypeVar("_E", bound=type)
_T = TypeVar("_T")


def _a_variable_of(store: Any) -> str:
    """How to get a variable of a store that a method of a raster works on, for a message.

    Args:
        store: The store.

    Returns:
        str: The call, with the first variable that has a grid. A series would be refused again.
    """
    names = [
        name for name in store.variable_names if store._declares_raster_plane(name)
    ]
    return f"nc.get_variable({names[0]!r})" if names else "nc.get_variable(<name>)"


def _refusal(store: Any, accessor: str, method: str) -> ValueError:
    """The error of a method that needs one variable.

    Args:
        store: The store it was called on.
        accessor: The engine, as `terrain`.
        method: The method, as `slope`.

    Returns:
        ValueError: It says what to call.
    """
    return ValueError(
        f"{method}() works on a raster, and a container has none of its own — its variables do. "
        f"Call it on one of them: `{_a_variable_of(store)}.{accessor}.{method}(...)`."
    )


def _needs_one_variable(
    accessor: str, *, works: tuple[str, ...] = ()
) -> Callable[[_E], _E]:
    """Let the public methods that an engine inherits refuse a store.

    A method that the class defines itself works on a store, unless the file was opened with
    `open_as_multi_dimensional=False`. Then it cannot go through the variables, and refuses too.

    Args:
        accessor: How the engine is reached, as `terrain` in `nc.terrain`.
        works: The inherited methods that do work on a store.

    Returns:
        Callable: The class decorator.
    """

    def guarded(method: Callable[..., Any], own: bool) -> Callable[..., Any]:
        @functools.wraps(method)
        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not (own and self._ds._is_root_container):
                raise _refusal(self._ds, accessor, method.__name__)
            return method(self, *args, **kwargs)

        return call

    def decorate(engine: _E) -> _E:
        own = set(vars(engine))
        for name in dir(engine):
            method = inspect.getattr_static(engine, name)
            kept = name.startswith("_") or name in works
            if inspect.isfunction(method) and not kept:
                setattr(engine, name, guarded(method, name in own))
        return engine

    return decorate


def _on_every_variable(
    store: NetCDFBase,
    operation: str,
    how: dict[str, Any],
    path: str | Path | None = None,
) -> NetCDFBase:
    """Run an operation that changes the grid on every variable of a store that lies on it.

    The 2-D coordinates of a curvilinear grid are among them, for they lie on it as well.

    Args:
        store: The store.
        operation: A method of the variable, or an engine and its method, as
            `spatial.wrap_longitude`.
        how: Its arguments.
        path: A file that the results are written to one by one.

    Returns:
        NetCDFBase: The store of the results, with the variables without a grid as they were.
    """
    return cast("NetCDFBase", store._apply_to_all_variables(operation, how, path))


def _on_the_values(
    store: NetCDFBase,
    method: str,
    how: dict[str, Any],
    holds: _Holds,
    caller: str | None = None,
) -> NetCDFBase:
    """Run a method of `analysis` on the values of every data variable of a store.

    The grid stays the one it is, so its axes keep their names. What tells where or how good the
    data are, such as the 2-D coordinates of a curvilinear grid or a quality flag, is no data. It
    is carried as it is, and so is a variable without a grid.

    Args:
        store: The store.
        method: The method.
        how: Its arguments.
        holds: What the cells of the results hold, which decides what is said of them.
        caller: What the user called, for the messages. `None` for `method`.

    Returns:
        NetCDFBase: The store of the results.

    Raises:
        ValueError: No data variable lies on the axes of the map.

    Warns:
        UserWarning: Some lie on other axes, such as the wind of a WRF file between the cells.
            They are carried as they are.
    """
    group = store._working_group()
    data = store.variable_names
    gridded = set(store._spatial_variable_names(group))
    others = [
        name
        for name in data
        if name not in gridded and store._looks_like_a_grid(group, name)
    ]
    advice = f"Work on one by itself: `nc.get_variable({(others or ['<name>'])[0]!r})`."
    if not gridded.intersection(data):
        raise ValueError(
            f"No data variable of this container lies on the axes of the map. Others are {others}. "
            f"{advice}"
        )
    if others:
        warnings.warn(
            f"{others} do not lie on the axes of the map and are left as they are. {advice}",
            stacklevel=_caller_stacklevel(),
        )

    rebuilt: dict[str, _Rebuilt] = {}

    def rebuild(var: NetCDFBase, name: str) -> _Rebuilt:
        if name in data:
            made = getattr(var.analysis, method)(**{**how, **_namesake(how, name)})
            rebuilt[name] = _as_rebuilt(var, made)
        else:
            rebuilt[name] = _Rebuilt(
                store._materialize_variable_array(var),
                list(var._band_dim_names),
                dict(var._band_dim_values_map),
                _read_no_data(var),
                var.geotransform,
                holds=_Holds.VALUES,
            )
        return rebuilt[name]

    result = _rebuilt_container(store, rebuild, caller=caller or method, holds=holds)
    _drop_invented_labels(result, rebuilt)
    return result


def _namesake(how: dict[str, Any], name: str) -> dict[str, Any]:
    """The other operand of `combine` for one variable: the one of its name, if it is a store.

    Args:
        how: The arguments of the method.
        name: The name of the variable, with its group.

    Returns:
        dict[str, Any]: The operand as `other`, or nothing when `how` has no store.

    Raises:
        ValueError: The store has no gridded variable of that name.
    """
    other = how.get("other")
    found = {}
    if getattr(other, "_is_root_container", False):
        store = cast("NetCDFBase", other)
        if name not in store._spatial_variable_names():
            raise ValueError(
                f"combine(): the other container has no variable {name!r} with a grid. It has "
                f"{store._spatial_variable_names()}."
            )
        found["other"] = store._require_raster_variable(name)
    return found


def _drop_invented_labels(store: NetCDFBase, rebuilt: dict[str, _Rebuilt]) -> None:
    """Take the labels away that the rebuild made up for dimensions without any.

    Such an axis is that of a WRF file, or of the difference of two stores whose dates disagree.
    With the numbers 0, 1, 2 it would seem to have dates.

    Args:
        store: The rebuilt store, which is changed.
        rebuilt: What each of its variables was made from, by its name.
    """
    group = cast("gdal.Group", store._working_group())
    labelled: set[str] = set()
    bare: set[str] = set()
    for name, made in rebuilt.items():
        # A dimension may have another name here, when two variables disagree about its labels.
        axes = cast("gdal.MDArray", open_mdarray(group, name)).GetDimensions()
        for before, axis in zip(made.band_names, axes):
            has_labels = made.values_map.get(before) is not None
            (labelled if has_labels else bare).add(axis.GetName())
    invented = (bare - labelled).intersection(group.GetMDArrayNames() or [])
    for name in invented:
        group.DeleteMDArray(name)
        store._band_dim_time_attrs.pop(name, None)
    if invented:
        store._invalidate_caches()
        store._restore_stamped_grid()


def _as_rebuilt(var: NetCDFBase, made: Any) -> _Rebuilt:
    """The cells of a result with the dimensions they have.

    Args:
        var: The variable that `made` is a result of.
        made: The result. It may have more steps than `var`, when it was combined with a variable
            that has more.

    Returns:
        _Rebuilt: The cells, with the labels of `made`, or those of `var` when it has none.
    """
    labelled = made if getattr(made, "_band_dim_names", None) else var
    names, sizes = list(labelled._band_dim_names), list(labelled._band_dim_sizes)
    labels = dict(labelled._band_dim_values_map)
    if int(np.prod(sizes)) != made.band_count:
        # The bands of a raster with several, which have no names.
        names, sizes, labels = ["bands"], [made.band_count], {}
    cells = np.asarray(made.read_array(squeeze=True))
    dated = [name for name in names if labels.get(name) is not None]
    return _Rebuilt(
        cells.reshape((*sizes, *cells.shape[-2:])),
        names,
        labels,
        _read_no_data(made),
        var.geotransform,
        time_attrs=labelled._kept_time_attrs(dated),
    )


def _returned(
    store: NetCDFBase,
    made: NetCDFBase,
    inplace: bool = False,
    path: str | Path | None = None,
) -> NetCDFBase:
    """What a method returns, by its `inplace` and `path`.

    Args:
        store: The store it was called on.
        made: The store of the results.
        inplace: Whether `store` takes over what `made` holds.
        path: A file for the result, or `None`.

    Returns:
        NetCDFBase: `store`, a store that reads `path`, or `made`.
    """
    if inplace:
        _keep_attributes(store._working_group(), made._working_group())
    if path is not None:
        made = made._persist_to(path)
    return _take_over(store, made) if inplace else made


def _keep_attributes(before: gdal.Group, made: gdal.Group) -> None:
    """Write the attributes of a group, and of those in it, that the results lack.

    Args:
        before: The group that is replaced.
        made: The one in its place, which is changed.
    """
    there = {one.GetName() for one in made.GetAttributes()}
    for one in before.GetAttributes():
        if one.GetName() not in there:
            write_single_attr(made, one.GetName(), one.Read())
    for name in set(before.GetGroupNames() or []) & set(made.GetGroupNames() or []):
        _keep_attributes(before.OpenGroup(name), made.OpenGroup(name))


def _take_over(store: NetCDFBase, made: NetCDFBase) -> NetCDFBase:
    """Let a store hold what another one does.

    Args:
        store: The store. A view of a group is one of `made` afterwards, or of the group that
            `made` is a view of.
        made: The other one.

    Returns:
        NetCDFBase: `store`.
    """
    store._replace_raster(made._raster)
    store._group_path = made._group_path
    store._invalidate_caches()
    store._restore_stamped_grid()
    return store


@_needs_one_variable("spatial", works=("set_crs",))
class _StoreSpatial(_Spatial):
    """`nc.spatial` of a whole store. `nc.crop` and its neighbours are the same operations."""

    _ds: NetCDFBase

    def crop(  # type: ignore[override]
        self,
        mask: Any = None,
        touch: bool = True,
        *,
        bbox: Bbox | list[float] | None = None,
        epsg: Any = None,
        all_touched: bool = False,
        path: str | Path | None = None,
    ) -> NetCDFBase:
        """Crop every variable. `nc.selection.crop` documents the arguments."""
        return self._ds.selection.crop(
            mask, touch, bbox=bbox, epsg=epsg, all_touched=all_touched, path=path
        )

    @stamps_history()
    def to_crs(  # type: ignore[override]
        self,
        crs: int | str | Any = None,
        method: str = DEFAULT_RESAMPLING,
        maintain_alignment: bool = False,
        *,
        cell_size: float | tuple[float, float] | None = None,
        bbox: Bbox | None = None,
        multithread: bool = False,
        to_epsg: int | str | Any = None,
        path: str | Path | None = None,
    ) -> NetCDFBase:
        """Reproject every variable. :meth:`NetCDFBase.to_crs` documents the arguments."""
        # The dict is built by hand, so a keyword added to this signature does not reach the
        # variables unless it is added here too. `cell_size`, `bbox` and `multithread` arrived
        # with #1645 and were dropped here, which returned the source resolution with no error and
        # no warning while a variable honoured the same call.
        how = {
            "crs": crs,
            "method": method,
            "maintain_alignment": maintain_alignment,
            "cell_size": cell_size,
            "bbox": bbox,
            "multithread": multithread,
            "to_epsg": to_epsg,
        }
        return _on_every_variable(self._ds, "to_crs", how, path)

    @stamps_history()
    def resample(  # type: ignore[override]
        self,
        cell_size: int | float | tuple[float, float],
        method: str = DEFAULT_RESAMPLING,
        path: str | Path | None = None,
    ) -> NetCDFBase:
        """Resample every variable. :meth:`NetCDFBase.resample` documents the arguments."""
        how = {"cell_size": cell_size, "method": method}
        return _on_every_variable(self._ds, "resample", how, path)

    @stamps_history()
    def align(  # type: ignore[override]
        self, alignment_src: Dataset, *, method: str = DEFAULT_RESAMPLING
    ) -> NetCDFBase:
        """Put every variable on another grid, as :meth:`NetCDFBase.align` says.

        Raises:
            ValueError: `alignment_src` is a store without a gridded variable.
        """
        how = {"alignment_src": alignment_src, "method": method}
        return _on_every_variable(self._ds, "align", how)

    def wrap_longitude(self) -> NetCDFBase:  # type: ignore[override]
        """Move every variable from the 0/360 frame of longitudes to the -180/180 frame.

        :meth:`~pyramids.dataset.engines.spatial._Spatial.wrap_longitude` says which grids it
        takes.
        """
        return _on_every_variable(self._ds, "spatial.wrap_longitude", {})


@_needs_one_variable("bands")
class _StoreBands(_Bands):
    """`nc.bands` of a whole store, which has no bands: only its variables do."""

    _ds: NetCDFBase

    def change_no_data_value(
        self,
        new_value: Any,
        old_value: Any | None = None,
        inplace: bool = False,
        *,
        path: str | Path | None = None,
    ) -> Dataset | None:
        """Change the no-data value of every gridded variable, its label and its cells (#2160).

        The rest of the store is as it was. A variable whose gaps hold another value than
        `old_value` gets the label too, so its gaps are values from then on. Change that one by
        itself.

        Args:
            new_value: The new no-data value, in the stored counts of a packed variable.
            old_value: The value of the cells that are to become `new_value`. `None` (default)
                takes the cells that are NaN.
            inplace: Whether to change this store. `False` (default) returns a new one.
            path: A file for the result.

        Returns:
            NetCDFBase: The changed store.

        Raises:
            NoDataValueError: A variable cannot hold `new_value`.
            ValueError: A list is given. A store takes one value for all variables.
        """
        group = self._ds._group_path
        whole = self._ds.copy()
        # The copy is one of the whole file, and a view of a group is about that group only.
        made = whole.get_group(group) if group else whole
        _write_no_data_of_variables(made, new_value, replaces=old_value)
        if path is not None:
            whole = whole._persist_to(path)
            made = whole.get_group(group) if group else whole
        return _take_over(self._ds, made) if inplace else made


@_needs_one_variable("cell", works=("rowcol", "xy"))
class _StoreCell(_Cell):
    """`nc.cell` of a whole store. The grid of the store tells where a cell is."""


@_needs_one_variable("cog")
class _StoreCOG(_COG):
    """`nc.cog` of a whole store."""


@_needs_one_variable("georef")
class _StoreGeoref(_Georef):
    """`nc.georef` of a whole store."""


@_needs_one_variable("terrain")
class _StoreTerrain(_Terrain):
    """`nc.terrain` of a whole store."""


@_needs_one_variable("vector")
class _StoreVector(_Vector):
    """`nc.vector` of a whole store."""


@_needs_one_variable("glyph", works=("animate", "plot"))
class _StoreGlyph(_NetCDFGlyph):
    """`nc.glyph` of a whole store. Its plots take the name of a variable."""


@_needs_one_variable("io", works=("write_lock", "write_target"))
class _StoreIO(_NetCDFIO):
    """`nc.io` of a whole store."""

    def to_file(
        self,
        path: str | Path,
        band: int = 0,
        tile_length: int | None = None,
        creation_options: dict[str, Any] | list[str] | None = None,
        driver: str | None = None,
        *,
        compute: bool = True,
        lock: Any = None,
        reopen: bool = True,
    ) -> Any:
        """Write the store as a netCDF file. A file of any other format holds one variable.

        :meth:`NetCDFBase.to_file` documents the arguments.
        """
        if not _is_netcdf_write(path, driver):
            raise _refusal(self._ds, "io", "to_file")
        return super().to_file(
            path,
            band,
            tile_length,
            creation_options,
            driver,
            compute=compute,
            lock=lock,
            reopen=reopen,
        )

    def to_dataframe(  # type: ignore[override]
        self, *, variables: Any = None, dropna: bool = False
    ) -> pd.DataFrame:
        """The table of all variables. `nc.interop.to_dataframe` documents the arguments."""
        return self._ds.interop.to_dataframe(variables=variables, dropna=dropna)


@_needs_one_variable("analysis", works=("animate", "plot"))
class _StoreAnalysis(_NetCDFAnalysis):
    """`nc.analysis` of a whole store.

    A method works on the data variables that lie on the axes of the map, see
    :func:`_on_the_values`. :class:`~pyramids.dataset.engines.analysis._Analysis` documents the
    arguments. `band` picks a step of one variable, so a store takes none.
    """

    def clip(
        self,
        min: Any = None,
        max: Any = None,
        bound_names: tuple[str, str] = ("min", "max"),
    ) -> Dataset:
        """Clamp every variable."""
        how = {"min": min, "max": max, "bound_names": bound_names}
        return _on_the_values(self._ds, "clip", how, _Holds.UNIT)

    def _refuse_a_band(self, method: str, band: int | None) -> None:
        """Refuse the number of a band, for each variable has steps of its own.

        Args:
            method: The method.
            band: The band, or `None` for all.

        Raises:
            ValueError: There is one.
        """
        if band is not None:
            raise ValueError(
                f"{method}(band=...) picks a step of one variable, and a container has several "
                f"variables. Call it on `{_a_variable_of(self._ds)}`, or leave `band` out."
            )

    def apply(
        self,
        func: Any,
        band: int | None = None,
        inplace: bool = False,
        *,
        elementwise: bool = False,
    ) -> Dataset | None:
        """Apply a function to every variable."""
        self._refuse_a_band("apply", band)
        how = {"func": func, "elementwise": elementwise}
        made = _on_the_values(self._ds, "apply", how, _Holds.OTHER)
        return _returned(self._ds, made, inplace)

    def combine(
        self,
        other: Dataset,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        band: int | None = None,
        no_data_value: Any = _DERIVE_NO_DATA,
    ) -> Dataset:
        """Combine every variable with a raster, or with the variable of its name in a store.

        The result has the variables of this store. One that only `other` has is left out.

        Raises:
            ValueError: `other` is a store without a variable of that name, or `band` is given.
        """
        self._refuse_a_band("combine", band)
        how = {"other": other, "func": func, "no_data_value": no_data_value}
        return _on_the_values(self._ds, "combine", how, _Holds.OTHER)

    def _fold(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        *,
        band: int | None = None,
        no_data_value: Any = _DERIVE_NO_DATA,
    ) -> Dataset:
        """What `nc * 2`, `-nc` and the other operators with one store do."""
        self._refuse_a_band("fold", band)
        how = {"func": func, "no_data_value": no_data_value}
        return _on_the_values(self._ds, "_fold", how, _Holds.OTHER, caller="arithmetic")

    def fill_domain(
        self, value: float | int, inplace: bool = False, path: str | Path | None = None
    ) -> Dataset | None:
        """Fill the cells with data in every variable."""
        made = _on_the_values(self._ds, "fill_domain", {"value": value}, _Holds.UNIT)
        return _returned(self._ds, made, inplace, path)

    def fillna(self, value: float | int) -> Dataset:
        """Fill the gaps in every variable."""
        return _on_the_values(self._ds, "fillna", {"value": value}, _Holds.UNIT)

    def round(self, decimals: int = 0) -> Dataset:
        """Round every variable."""
        return _on_the_values(self._ds, "round", {"decimals": decimals}, _Holds.VALUES)

    def astype(self, dtype: Any, *, no_data_value: Any = KEEP_NO_DATA) -> Dataset:
        """Change the data type of every variable."""
        how = {"dtype": dtype, "no_data_value": no_data_value}
        made = _on_the_values(self._ds, "astype", how, _Holds.VALUES)
        if no_data_value is not KEEP_NO_DATA:
            _forget_the_old_no_data(made)
        return made

    def sieve(
        self,
        threshold: int,
        *,
        band: int | None = None,
        connectedness: int = 4,
        mask: Dataset | None = None,
    ) -> Dataset:
        """Remove small clumps from every step of every variable."""
        self._refuse_a_band("sieve", band)
        how = {
            "threshold": threshold,
            "band": None,
            "connectedness": connectedness,
            "mask": mask,
        }
        return _on_the_values(self._ds, "sieve", how, _Holds.VALUES)


#: The engine of a variable, and the one that a store has in its place.
ENGINES: dict[type, type] = {
    _Bands: _StoreBands,
    _Cell: _StoreCell,
    _COG: _StoreCOG,
    _Georef: _StoreGeoref,
    _NetCDFAnalysis: _StoreAnalysis,
    _NetCDFGlyph: _StoreGlyph,
    _NetCDFIO: _StoreIO,
    _Spatial: _StoreSpatial,
    _Terrain: _StoreTerrain,
    _Vector: _StoreVector,
}


def engine_of_a_store(engine: Callable[[Any], _T]) -> Callable[[Any], _T]:
    """The engine that a store has where a variable has `engine`.

    Args:
        engine: The class of the engine of a variable.

    Returns:
        Callable: The class for a store.
    """
    return cast("Callable[[Any], _T]", ENGINES.get(cast(type, engine), engine))
