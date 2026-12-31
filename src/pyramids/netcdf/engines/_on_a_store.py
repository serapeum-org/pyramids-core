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
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from pyramids.base._array_ops import KEEP_NO_DATA
from pyramids.base._cf_history import stamps_history
from pyramids.base._domain import _DERIVE_NO_DATA
from pyramids.base._resampling import DEFAULT_RESAMPLING
from pyramids.dataset.engines.bands import _Bands
from pyramids.dataset.engines.cell import _Cell
from pyramids.dataset.engines.cog import _COG
from pyramids.dataset.engines.georef import _Georef
from pyramids.dataset.engines.spatial import _Spatial
from pyramids.dataset.engines.terrain import _Terrain
from pyramids.dataset.engines.vectorize import _Vector
from pyramids.netcdf.engines._along_dim import _Holds, _said_of_result
from pyramids.netcdf.netcdf import (
    _is_netcdf_write,
    _NetCDFAnalysis,
    _NetCDFGlyph,
    _NetCDFIO,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pandas as pd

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
    said_of: Callable[[Any], dict[str, Any]] | None = None,
    *,
    stored: bool = False,
    path: str | Path | None = None,
) -> NetCDFBase:
    """Run an operation on every gridded variable of a store.

    Args:
        store: The store.
        operation: The engine and the method, as `analysis.round`, or a method of the variable.
        how: Its arguments.
        said_of: Which attributes of a variable hold for its result. `None` keeps them all.
        stored: Whether it works on the stored values, so that a packed variable stays packed.
        path: A file that the results are written to one by one.

    Returns:
        NetCDFBase: The store of the results, with the variables without a grid as they were.
    """
    made = store._apply_to_all_variables(
        operation, how, path, value_preserving=stored, said_of=said_of
    )
    return cast("NetCDFBase", made)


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
    if path is not None:
        made = made._persist_to(path)
    if inplace:
        store._replace_raster(made._raster)
        store._invalidate_caches()
        store._restore_stamped_grid()
        made = store
    return made


def _values_still(var: Any) -> dict[str, Any]:
    """The attributes that hold for the same values, rounded or in another type."""
    return _said_of_result(var, _Holds.VALUES)


def _unit_still(var: Any) -> dict[str, Any]:
    """The attributes that hold for other values in the same unit."""
    return _said_of_result(var, _Holds.UNIT)


def _name_still(var: Any) -> dict[str, Any]:
    """The attributes that hold for the values of any function, which may have another unit."""
    return _said_of_result(var, _Holds.OTHER)


def _but_the_old_sentinel(said: dict[str, Any]) -> dict[str, Any]:
    """Attributes without `missing_value`, which names the no-data value of before."""
    return {
        name: value for name, value in said.items() if name.lower() != "missing_value"
    }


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
        return _on_every_variable(self._ds, "to_crs", how, stored=True, path=path)

    @stamps_history()
    def resample(  # type: ignore[override]
        self,
        cell_size: int | float | tuple[float, float],
        method: str = DEFAULT_RESAMPLING,
        path: str | Path | None = None,
    ) -> NetCDFBase:
        """Resample every variable. :meth:`NetCDFBase.resample` documents the arguments."""
        how = {"cell_size": cell_size, "method": method}
        return _on_every_variable(self._ds, "resample", how, stored=True, path=path)

    @stamps_history()
    def align(  # type: ignore[override]
        self, alignment_src: Dataset, *, method: str = DEFAULT_RESAMPLING
    ) -> NetCDFBase:
        """Put every variable on another grid, as :meth:`NetCDFBase.align` says.

        Raises:
            ValueError: `alignment_src` is a store without a gridded variable.
        """
        how = {"alignment_src": alignment_src, "method": method}
        return _on_every_variable(self._ds, "align", how, stored=True)

    def wrap_longitude(self) -> NetCDFBase:  # type: ignore[override]
        """Move every variable from the 0/360 frame of longitudes to the -180/180 frame.

        :meth:`~pyramids.dataset.engines.spatial._Spatial.wrap_longitude` says which grids it
        takes.
        """
        return _on_every_variable(self._ds, "spatial.wrap_longitude", {}, stored=True)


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

        What has no grid is carried through as it is.

        Args:
            new_value: The new no-data value.
            old_value: The value of the cells that are to become `new_value`. `None` (default)
                takes the cells that are NaN.
            inplace: Whether to change this store. `False` (default) returns a new one.
            path: A file for the result.

        Returns:
            NetCDFBase: The changed store.
        """
        made = _on_every_variable(
            self._ds,
            "bands.change_no_data_value",
            {"new_value": new_value, "old_value": old_value},
            lambda var: _but_the_old_sentinel(var._variable_attrs),
            stored=True,
        )
        return _returned(self._ds, made, inplace, path)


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


@_needs_one_variable("analysis", works=("animate", "clip", "plot"))
class _StoreAnalysis(_NetCDFAnalysis):
    """`nc.analysis` of a whole store.

    :class:`~pyramids.dataset.engines.analysis._Analysis` documents the arguments. `band` picks a
    step of one variable, so a store takes none.
    """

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
        made = _on_every_variable(self._ds, "analysis.apply", how, _name_still)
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

        Raises:
            ValueError: `other` is a store without a variable of that name, or `band` is given.
        """
        self._refuse_a_band("combine", band)
        how = {"other": other, "func": func, "no_data_value": no_data_value}
        return _on_every_variable(
            self._ds, "analysis._combine_with_its_namesake", how, _name_still
        )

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
        return _on_every_variable(self._ds, "analysis._fold", how, _name_still)

    def fill_domain(
        self, value: float | int, inplace: bool = False, path: str | Path | None = None
    ) -> Dataset | None:
        """Fill the cells with data in every variable."""
        made = _on_every_variable(
            self._ds, "analysis.fill_domain", {"value": value}, _unit_still
        )
        return _returned(self._ds, made, inplace, path)

    def fillna(self, value: float | int) -> Dataset:
        """Fill the gaps in every variable."""
        return _on_every_variable(
            self._ds, "analysis.fillna", {"value": value}, _unit_still
        )

    def round(self, decimals: int = 0) -> Dataset:
        """Round every variable."""
        return _on_every_variable(
            self._ds, "analysis.round", {"decimals": decimals}, _values_still
        )

    def astype(self, dtype: Any, *, no_data_value: Any = KEEP_NO_DATA) -> Dataset:
        """Change the data type of every variable."""
        how = {"dtype": dtype, "no_data_value": no_data_value}
        return _on_every_variable(
            self._ds,
            "analysis.astype",
            how,
            _values_still
            if no_data_value is KEEP_NO_DATA
            else lambda var: _but_the_old_sentinel(_values_still(var)),
        )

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
        return _on_every_variable(self._ds, "analysis.sieve", how, stored=True)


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
