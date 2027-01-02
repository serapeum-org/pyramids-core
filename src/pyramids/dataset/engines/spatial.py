"""Spatial engine.

Owns the Spatial family of operations on a Dataset. Accessed as
``ds.spatial``; the same-named facades on ``Dataset`` were removed at 0.90.0 (#1645), so the
engine is now the only spelling.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload
from xml.sax.saxutils import escape  # nosec B406 - output escaping only

import numpy as np
from geopandas.geodataframe import GeoDataFrame
from osgeo import gdal, osr
from pyproj import Transformer

from pyramids.base._bbox import Bbox
from pyramids.base._cf_history import stamps_history
from pyramids.base._domain import (
    fits_dtype,
    free_no_data,
    is_no_data,
    is_stored_no_data,
    no_data_candidates,
)
from pyramids.base._errors import NoDataValueError
from pyramids.base._packing import (
    carry_packing,
)
from pyramids.base._resampling import (
    DEFAULT_RESAMPLING,
    resolve_resampling,
)
from pyramids.base.crs import (
    crs_equal,
    crs_from_user_input,
    crs_spec,
    epsg_of_crs,
    reproject_coordinates,
    require_crs_spec,
    sr_from_epsg,
    sr_from_user_input,
    sr_from_wkt,
)
from pyramids.dataset._seam import (
    _crop_seam_halves,
    _NoWholeCellError,
    _require_antimeridian_seam,
    _stitch_lon_halves,
)
from pyramids.dataset.abstract_dataset import RasterBase
from pyramids.feature import FeatureCollection
from pyramids.feature import _ogr as _feature_ogr

if TYPE_CHECKING:
    from pyramids.dataset.dataset import Dataset

from pyramids.base._grid import grid_size
from pyramids.base.georeference import GeoReference
from pyramids.dataset._mask import (
    carry_alpha,
    counted_cells,
    give_mask,
    has_alpha,
)
from pyramids.dataset.engines._base import _Engine
from pyramids.dataset.engines._validate import check_all_touched
from pyramids.dataset.engines._warp import carry_raster_metadata, warp_to_dataset
from pyramids.dataset.engines._warp import dst_srs_arg as _dst_srs_arg
from pyramids.dataset.engines.vectorize import _Vector
from pyramids.dataset.transform import GeoTransform
from pyramids.dataset.window import _GRID_SNAP_TOLERANCE, Window

_WHOLE_CELL_SLACK = 1e-3
"""How far inside a grid line, in cells, an edge still counts as on it for `touch=False`.

This is the value of GDAL's `cropToCutline`, which chose these cells before. It is wider than
`_GRID_SNAP_TOLERANCE`, so a crop on a north-up grid keeps the cells it always had.
"""

_NO_DATA_KEPT = (
    "crop produced no valid pixels: the bbox / polygon does not overlap any valid (non-no-data) "
    "data in the dataset."
)
_NO_WHOLE_CELL = (
    "crop produced no valid pixels: no whole cell lies inside the bounding box of the polygon. "
    "Pass touch=True to keep the cells whose centre it holds."
)
_MASK_CRS_ASSUMED = (
    "The mask has no CRS, so its coordinates were read in the CRS of the raster."
)


@overload
def _resolve_resolution(
    cell_size: float | tuple[float, float] | list[float],
) -> tuple[float, float]: ...


@overload
def _resolve_resolution(cell_size: None) -> tuple[None, None]: ...


def _resolve_resolution(
    cell_size: float | tuple[float, float] | list[float] | None,
) -> tuple[float | None, float | None]:
    """Resolve a ``cell_size`` argument to a positive ``(x_res, y_res)`` pair.

    Accepts a scalar (square cells), an ``(x_res, y_res)`` pair (non-square cells), or ``None``
    (returned as ``(None, None)`` so callers can let GDAL infer the output resolution).

    Args:
        cell_size: Output pixel size — a scalar, an ``(x_res, y_res)`` sequence, or ``None``.

    Returns:
        tuple: ``(x_res, y_res)``; both ``None`` when ``cell_size`` is ``None``.

    Raises:
        ValueError: If the pair is not length 2, or any resolution is not positive.
    """
    result: tuple[float | None, float | None]
    if cell_size is None:
        result = (None, None)
    else:
        if isinstance(cell_size, (tuple, list)):
            if len(cell_size) != 2:
                raise ValueError(
                    f"cell_size must be a scalar or an (x_res, y_res) pair, got {cell_size!r}."
                )
            x_res, y_res = float(cell_size[0]), float(cell_size[1])
        else:
            x_res = y_res = float(cell_size)
        if x_res <= 0 or y_res <= 0:
            raise ValueError(f"cell_size must be positive, got {cell_size!r}.")
        result = (x_res, y_res)
    return result


def _validate_warp_bbox(
    bbox: Bbox | None,
) -> None:
    """Validate a reprojection `bbox` -- length 4 and `min < max` on both axes.

    `None` is allowed (no cropping). Used by :meth:`Spatial.to_crs`.

    Args:
        bbox: `(min_x, min_y, max_x, max_y)` in the target CRS, or `None`.

    Raises:
        ValueError: `bbox` is not length 4, or `min_x >= max_x` / `min_y >= max_y`.
    """
    if bbox is None:
        return
    if len(bbox) != 4:
        raise ValueError(f"bbox must be (min_x, min_y, max_x, max_y), got {bbox!r}.")
    min_x, min_y, max_x, max_y = bbox
    if min_x >= max_x or min_y >= max_y:
        raise ValueError(
            f"bbox must have min_x < max_x and min_y < max_y, got {bbox!r}."
        )


def _survives_a_c_double(value: Any) -> bool:
    """Whether `value` round-trips through the C double GDAL parses it into.

    `gdal.WarpOptions(dstNodata=...)` takes text and parses it as a double, so
    an integer beyond 2**53 reaches the warp as a different number. A float is
    already one, and `NaN` is carried by name.

    Args:
        value: The candidate fill.

    Returns:
        bool: `True` when GDAL will receive exactly this value.
    """
    if isinstance(value, (float, np.floating)):
        survives = True
    else:
        # No guard around the cast: every value reaching here is a fill, which
        # `fits_dtype` has already established is a finite number of the band's
        # own dtype, so the only question left is whether the double keeps it.
        survives = int(float(value)) == int(value)
    return survives


class _Spatial(_Engine["Dataset"]):
    """Mixin providing CRS, resampling, alignment and cropping operations for Dataset.

    Owns `set_crs`, `to_crs`, `wrap_longitude`, `resample`, `fill_gaps`, `same_grid`,
    `align` and `crop`. The same-named facades on `Dataset` were
    removed at 0.90.0 (#1645), so the engine is now the only spelling.

    `crop` is the **single owner of the crop fill policy**: a rectangular array
    has no way to hold an absent cell, so the cells a mask excludes need a
    number, and it is not always the source's declared sentinel. See
    :meth:`_crop_fill_values` for how one is derived when the band declares
    nothing storable, and :meth:`_empty_cell_marks` for how `to_crs`, `align` and
    a crop to a polygon use the same rule.
    """

    def _get_crs(self) -> str:
        """Get coordinate reference system."""
        return str(self._ds.raster.GetProjection())

    def set_crs(self, crs: str | None = None, epsg: int | None = None) -> None:
        """Set the Coordinate Reference System (CRS).

        Assign the CRS of the raster in place, from either a WKT string (`crs`) or an EPSG
        code (`epsg`). Exactly one of the two must be supplied. On a NetCDF container every
        gridded variable gets it, and so does all that is made from the container. On one
        variable, all that is made from the variable gets it. The container and its other
        variables keep theirs.

        The cells do not change. Use `to_crs` to move them to another CRS. They are not read
        either, but for a NetCDF variable that uses a dimension twice, as `(time, level, level)`.

        Args:
            crs (str | None):
                Optional if epsg is specified. An empty string takes the CRS away. WKT string. i.e.
                    ```
                    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84", 6378137,298.257223563,AUTHORITY["EPSG","7030"],
                    AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",
                    0.0174532925199433,AUTHORITY["EPSG","9122"]],AXIS["Latitude",NORTH],AXIS["Longitude",EAST],
                    AUTHORITY["EPSG","4326"]]'
                    ```
            epsg (int | None):
                Optional if crs is specified. EPSG code specifying the projection.

        Returns:
            None: The CRS is set on the underlying dataset in place.

        Raises:
            ReadOnlyError: If the dataset is opened read-only.
            TypeError: If the dataset is backed by an ASCII driver, which cannot store a CRS.
            ValueError: If neither `crs` nor `epsg` is provided.

        Examples:
            - Say which CRS a raster without one is in:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> grid = GeoReference(geo=(5e5, 1e3, 0.0, 4e6, 0.0, -1e3), epsg=None)
                >>> raster = Dataset.from_array(np.zeros((2, 2)), geo_ref=grid)
                >>> print(raster.epsg)
                None
                >>> raster.spatial.set_crs(epsg=32636)
                >>> raster.epsg
                32636

                ```
            - Do the same for a variable of a NetCDF container, and go on with it:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf import GeoReference, NetCDF
                >>> grid = GeoReference(geo=(5e5, 1e3, 0.0, 4e6, 0.0, -1e3), epsg=None)
                >>> store = NetCDF.from_array(np.zeros((2, 2)), geo_ref=grid, variable_name="t")
                >>> t = store.get_variable("t")
                >>> t.spatial.set_crs(epsg=32636)
                >>> (t + 1).epsg
                32636
                >>> print(store.get_variable("t").epsg)
                None

                ```
            - Take the CRS away:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> grid = GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326)
                >>> raster = Dataset.from_array(np.zeros((2, 2)), geo_ref=grid)
                >>> raster.spatial.set_crs(crs="")
                >>> print(raster.epsg)
                None

                ```

        See Also:
            to_crs: Reproject the cells to another CRS.
        """
        # ASCII cannot store a CRS in any mode, so that TypeError takes precedence
        # over the read-only guard below.
        if self._ds.driver_type == "ascii":
            raise TypeError(
                "Setting CRS for ASCII file is not possible, you can save the files to a geotiff and then "
                "reset the crs"
            )
        # Validate the arguments before the read-only guard so an invalid call
        # (neither crs nor epsg) reports the actionable ValueError regardless of
        # access mode, rather than a ReadOnlyError that hides the real mistake.
        if crs is None and epsg is None:
            raise ValueError("Either crs or epsg must be provided.")
        self._ds._require_writable("set the CRS")
        # first change the projection of the gdal dataset object
        # second change the epsg attribute of the Dataset object
        if crs is not None:
            self._ds._write_projection(crs)
            # An empty crs string means "no CRS", which propagates as None
            # rather than being tagged WGS 84 (ARC-26).
            self._ds._epsg = epsg_of_crs(crs)
        else:
            # crs is None here, so epsg is not None (the neither-None check above
            # rejects both being None); cast narrows it for the type checker without
            # a redundant always-true runtime condition.
            sr = sr_from_epsg(cast(int, epsg))
            self._ds._write_projection(sr.ExportToWkt())
            self._ds._epsg = epsg
        # The variables of a container have a CRS of their own.
        self._ds._spread_crs()
        # A NetCDFBase container derives its CRS from its variables and memoises the
        # result, so both caches are stale now. Without this, clearing a
        # container's CRS is a no-op: `_get_crs` falls straight back to the
        # cached borrowed value (ARC-26).
        # The inferred-CF cache exists on every Dataset; the container ones only
        # on NetCDFBase. All three derive from the projection just replaced.
        self._ds.__dict__.pop("_cf_crs_cache", None)
        if hasattr(self._ds, "_container_crs_cache"):
            self._ds._container_crs_cache = None
            self._ds._crs_cache = None  # type: ignore[attr-defined]
            # Leave it False: the property re-resolves on the next read. Setting
            # it True here (as an earlier revision did, two lines below) pinned
            # the pre-set answer and made clearing a CRS a no-op.
            self._ds._epsg_resolved = False  # type: ignore[attr-defined]

    @stamps_history()
    def to_crs(
        self,
        crs: int | str | Any = None,
        method: str = DEFAULT_RESAMPLING,
        maintain_alignment: bool = False,
        *,
        cell_size: float | tuple[float, float] | None = None,
        bbox: Bbox | None = None,
        multithread: bool = False,
        to_epsg: int | str | Any = None,
    ) -> Dataset:
        """Reproject the dataset to any projection.

            (default the WGS84 web mercator projection, without resampling)

        Args:
            crs (int | str | pyproj.CRS):
                The target CRS. Accepts any form :meth:`pyproj.CRS.from_user_input`
                understands: an EPSG reference number (`3857`), an authority string
                (`"EPSG:3857"`, `"ESRI:54030"` for Robinson, `"ESRI:54009"` for
                Mollweide), a bare numeric string (`"3857"`), a WKT or PROJ4 string
                (`"+proj=ortho +lat_0=39 +lon_0=-9 +datum=WGS84"`), or a
                :class:`pyproj.CRS`. Projections without an EPSG code (orthographic,
                Robinson, Mollweide, polar-stereographic variants) are warped directly
                against the spatial reference; cells outside the projection domain
                are filled with the source's nodata value when one is configured, or
                with a value that the data does not use otherwise (see the note).
            method (str):
                Resampling method, case-insensitive. Default is "nearest neighbor". Allowed values: "nearest"
                (alias "nearest neighbor"), "bilinear", "cubic", "cubic_spline", "lanczos", "average",
                "mode", "max", "min", "med", "q1", "q3", "sum", and "rms" (the GDAL warp algorithms;
                "sum"/"rms" need GDAL >= 3.1/3.3). See https://gisgeography.com/raster-resampling/.
                Note: the aggregating algorithms ("min", "max", "average", "mode", "med", "q1", "q3", "sum",
                "rms") honour the source no-data value when the raster declares one — no-data cells are excluded
                from the kernel, and a kernel that is entirely no-data yields no-data. A raster with no no-data
                marker has nothing to exclude, so every cell (including a sentinel fill such as 9999) counts as
                valid data.
            maintain_alignment (bool):
                True to maintain the number of rows and columns of the raster the same after reprojection.
                Default is False.
            cell_size (float | tuple, keyword-only):
                Optional output pixel size in target-CRS units. A scalar gives square cells; an
                `(x_res, y_res)` pair gives non-square cells. `None` (default) lets GDAL pick the
                output resolution. Not supported together with `maintain_alignment=True`.
            bbox (tuple, keyword-only):
                Optional `(min_x, min_y, max_x, max_y)` output extent in the **target** CRS;
                `None` (default) covers the warped source extent. Not supported together with
                `maintain_alignment=True`.
            multithread (bool, keyword-only):
                Pass `multithread=True` to GDAL's warper. Default `False`. Ignored on the
                `maintain_alignment=True` path (which does not warp).
            to_epsg (int | str | pyproj.CRS, keyword-only):
                Deprecated alias of `crs` (removed in 0.90.0) — `crs` is the right name
                since it accepts any CRS form, not just an EPSG code. Passing both raises.

        Returns:
            Dataset:
                A new reprojected Dataset.

        Note:
            **The cells that the raster does not reach are no-data.** A reprojected
            raster lies tilted inside its new box, so the corners of the box hold no
            data. They get the no-data value of the raster. A raster that declares
            none gets a value that its data does not use, and the result declares
            it: `NaN` for floats, and for whole numbers a value that no band holds,
            such as -9999. GDAL would write `0`, which reads as a measurement.

            Finding that value reads a raster of whole numbers once, so declare a
            no-data value on it to keep the reprojection lazy. A band that uses
            every such value, such as a byte image that holds all 256, gets a mask
            of the empty cells instead: they hold `0`, and
            `io.read_array(masked=True)` leaves them out.

        Raises:
            CRSError:
                `crs` cannot be interpreted as a CRS.
            TypeError:
                `method` is not a string.
            ValueError:
                `method` is not one of the supported interpolation methods.

        Examples:
            - Reproject a small 4326 raster to Web Mercator (EPSG:3857). The
              source cell size of 0.05° expands to roughly 5566 m near the
              equator and the EPSG of the result confirms the warp:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.rand(4, 5, 5)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.05, epsg=4326),
              ... )
              >>> dataset.epsg
              4326
              >>> reprojected = dataset.spatial.to_crs(3857)
              >>> reprojected.epsg
              3857
              >>> reprojected.band_count
              4

              ```
            - A raster over Europe lies tilted in its box in EPSG:3035, so 155 cells of
              the box hold no data. The raster declares no no-data value, so the result
              declares one that the data does not use:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> europe = Dataset.from_array(
              ...     np.full((20, 20), 7, dtype="int16"),
              ...     geo_ref=GeoReference(geo=(-20.0, 2.0, 0.0, 70.0, 0.0, -2.0), epsg=4326),
              ...     no_data_value=None,
              ... )
              >>> warped = europe.spatial.to_crs(3035)
              >>> int(warped.no_data_value[0])
              -9999
              >>> cells = warped.io.read_array(masked=True)
              >>> int(np.ma.getmaskarray(cells).sum())
              155
              >>> float(cells.mean())
              7.0

              ```
            - Reproject to a non-EPSG CRS via an ESRI authority string
              (Robinson, `ESRI:54030`):

              ```python
              >>> import numpy as np
              >>> from osgeo import osr
              >>> from pyramids.dataset import Dataset
              >>> arr = np.ones((5, 5), dtype=np.float32)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326),
              ... )
              >>> robinson = dataset.spatial.to_crs("ESRI:54030")
              >>> "Robinson" in osr.SpatialReference(wkt=robinson.crs).GetName()
              True

              ```
            - Reproject to a bespoke orthographic projection via a proj4 string
              (no authority code at all):

              ```python
              >>> import numpy as np
              >>> from osgeo import osr
              >>> from pyramids.dataset import Dataset
              >>> arr = np.ones((5, 5), dtype=np.float32)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326),
              ... )
              >>> proj4 = "+proj=ortho +lat_0=39 +lon_0=-9 +datum=WGS84 +units=m +no_defs"
              >>> ortho = dataset.spatial.to_crs(proj4)
              >>> osr.SpatialReference(wkt=ortho.crs).IsProjected()
              1
              >>> ortho.epsg is None  # a bespoke projection has no EPSG code
              True

              ```
            - Contrast `maintain_alignment=False` (default) with
              `maintain_alignment=True`. At 60°N a 4326 → 3857 warp distorts
              cell sizes substantially, so the default `gdal.Warp` heuristic
              picks a different output shape from the source; the alignment-
              preserving path keeps the source row/column count and absorbs the
              distortion into the per-axis cell size instead:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> arr = np.ones((10, 10), dtype=np.float32)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(10.0, 60.5), cell_size=0.1, epsg=4326),
              ... )
              >>> default_warp = dataset.spatial.to_crs(3857)
              >>> (default_warp.rows, default_warp.columns)
              (13, 6)
              >>> aligned = dataset.spatial.to_crs(3857, maintain_alignment=True)
              >>> (aligned.rows, aligned.columns)
              (10, 10)

              ```

        See Also:
            - :meth:`Spatial.set_crs`: Tag the dataset with a new CRS *without*
              warping the pixels (use when the source CRS metadata is wrong,
              not when you want a reprojection).
            - :meth:`Spatial.resample`: Change the cell size without changing
              the CRS.
            - :func:`pyramids.base.crs.sr_from_user_input`: The helper that
              resolves every accepted CRS form to an
              :class:`osr.SpatialReference`.

        """
        # Reprojection is meaningless without a source CRS: GDAL would warp from
        # an unknown frame and the result would carry `to_epsg` as an unearned
        # claim, with the geotransform untouched. This is the operation
        # `require_crs_spec` exists for, so guard it here rather than only at the
        # callers (ARC-26).
        if to_epsg is not None:
            if crs is not None:
                raise ValueError("to_crs: pass either `crs` or `to_epsg`, not both")
            warnings.warn(
                "`to_epsg=` is deprecated and will be removed in 0.90.0; use `crs=` "
                "(it takes any CRS form, not just an EPSG code).",
                DeprecationWarning,
                # The caller, past the frame `stamps_history` adds.
                stacklevel=3,
            )
            crs = to_epsg
        if crs is None:
            raise TypeError("to_crs() missing the required CRS argument `crs`")
        require_crs_spec(self._ds.epsg, self._ds.crs, "reproject to another CRS")
        dst_sr = sr_from_user_input(crs)
        resampling_method: int = resolve_resampling(method)

        if maintain_alignment:
            # Reject cell_size/bbox before validating them, so the more specific "not supported
            # with maintain_alignment" error wins over the generic shape/positivity check. That
            # path keeps the source row/column count and does not warp, so neither applies.
            if cell_size is not None:
                raise ValueError(
                    "cell_size is not supported with maintain_alignment=True (that path keeps the "
                    "source row/column count). Use maintain_alignment=False to set the output cell size."
                )
            if bbox is not None:
                raise ValueError(
                    "bbox is not supported with maintain_alignment=True (that path keeps the source "
                    "extent). Use maintain_alignment=False to crop the reprojected output."
                )
            dst_obj = self._reproject_with_ReprojectImage(dst_sr, resampling_method)
        else:
            # A root MDIM container has no single raster to warp: GDAL fails deep inside
            # `gdal.Warp` with "Input file ... not recognised". `warped_view` guarded this and
            # named the way through; it was removed in 0.90.0 (#1645) having pointed callers
            # here, so the guard belongs on this path rather than disappearing with it.
            if getattr(self._ds, "_is_root_container", False):
                raise ValueError(
                    "the lazy reprojection works on a single variable, not a root NetCDF "
                    "container -- call get_variable(<name>) first and reproject that, or call "
                    "to_crs() on the container itself, which fans out per variable."
                )
            # cell_size may be a scalar (square) or an (x_res, y_res) pair (non-square output).
            x_res, y_res = _resolve_resolution(cell_size)
            _validate_warp_bbox(bbox)
            # The raster lies tilted in its new box, so the corners hold no data. They get
            # a value that is declared, or a mask, and not GDAL's `0`.
            fills, masked = self._empty_cell_marks()
            # format="VRT" + warp_to_dataset's default access="read_only"/pin=True give a lazy,
            # pinned reprojected view.
            dst_obj = warp_to_dataset(
                self._ds,
                gdal.WarpOptions(
                    dstSRS=_dst_srs_arg(dst_sr),
                    format="VRT",
                    resampleAlg=resampling_method,
                    xRes=x_res,
                    yRes=y_res,
                    outputBounds=bbox,
                    multithread=multithread,
                    dstNodata=self._warp_nodata(fills),
                    dstAlpha=masked,
                ),
                error_message="GDAL could not reproject the dataset.",
                alpha_is_mask=masked,
            )
            if fills is not None:
                self._declare_fills(dst_obj, fills)

        return dst_obj

    def _warped_view_impl(
        self,
        crs: int | str | Any,
        method: str = DEFAULT_RESAMPLING,
        *,
        cell_size: float | tuple[float, float] | None = None,
        bbox: Bbox | None = None,
    ) -> Dataset:
        """Reproject to a lazy view with :meth:`to_crs`, giving the warper a thread pool.

        Args:
            crs: Target CRS, as an EPSG code or any pyproj-acceptable spec.
            method: Resampling method name.
            cell_size: Output cell size; `None` keeps the source resolution.
            bbox: Output bounds to pin, as `(west, south, east, north)`.

        Returns:
            Dataset: A lazy read-only warped VRT view.
        """
        # The lazy, bbox-croppable, multithreaded case of to_crs: its default
        # (maintain_alignment=False) already builds a pinned read-only warped VRT via
        # warp_to_dataset(format="VRT"); this only pins outputBounds + multithread.
        return self.to_crs(
            crs, method, cell_size=cell_size, bbox=bbox, multithread=True
        )

    def _get_epsg(self) -> int | None:
        """Get the EPSG number.

            This function reads the projection of a GEOGCS file or tiff file.

        Returns:
            int: EPSG number.
        """
        prj = self._get_crs()
        # No projection means no EPSG; None propagates instead of a
        # fabricated WGS 84 code (ARC-26).
        epsg = epsg_of_crs(prj)

        return epsg

    def wrap_longitude(self) -> Dataset:
        """Wrap a global raster's longitude from the 0/360 frame to the -180/180 frame.

        The wrap is a pure column roll (no resampling): the columns whose longitude is greater than
        180 (the western hemisphere in the -180/180 frame) move to the front, the remaining columns
        follow, and the geotransform's top-left x is moved to -180. The raster must span the whole
        globe (its last longitude must exceed 180).

        Two execution paths, selected automatically by the source:

        - **File-backed source** (a real on-disk raster): the roll is built as a lazy two-source VRT,
          so no pixel data is read until the result is used (read, plotted, cropped, or written).
        - **In-memory source** (e.g. a NetCDF variable view from ``get_variable``, which has no
          filename for a VRT to reference): an eager fallback copies the dataset once via
          ``MEM.CreateCopy`` (preserving all metadata) and rolls the columns in place, so the source
          is read only once.

        Returns:
            Dataset:
                A new dataset of the same class on the -180/180 grid. Same shape, dtype, band count,
                no-data value, and CRS as the source; only the columns and the top-left x change.
                File-backed inputs yield a VRT-backed (lazy) dataset; in-memory inputs an MEM-backed
                one.

        Raises:
            ValueError: If the grid is not a global 0-360 grid — it must span ~360° of longitude
                (within one cell) and lie in the 0-360 frame (its last longitude exceeds 180).
                Regional windows and grids already in the -180/180 frame are rejected.

        Examples:
            - Shift an in-memory 0-360 global raster and inspect the new extent:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.arange(360, dtype=np.float32).reshape(1, 360)
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     no_data_value=-9999.0,
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.5), cell_size=1.0, epsg=4326),
                ... )
                >>> shifted = ds.spatial.wrap_longitude()
                >>> shifted.top_left_corner[0]
                -180.0
                >>> bool(shifted.lon.max() < 180)
                True
                >>> shifted.io.read_array(band=0).shape
                (1, 360)

                ```
            - A raster that does not span the globe raises ``ValueError``:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> ds = Dataset.from_array(
                ...     np.ones((3, 3), dtype=np.float32),
                ...     no_data_value=-9999.0,
                ...     geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=0.05, epsg=4326),
                ... )
                >>> ds.spatial.wrap_longitude()  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: wrap_longitude requires a global grid ...

                ```

        See Also:
            to_crs: Reproject to a different CRS (a full warp, not a column roll).
        """
        lon = self._ds.lon
        # Require a grid that actually spans the globe in the 0-360 frame: the longitudinal extent
        # (n_columns * cell) must be ~360° (within one cell), and the last longitude must exceed 180.
        # This rejects regional windows (e.g. 200-330) and grids already in the -180/180 frame, which
        # the bare `lon[-1] > 180` check would have silently mis-wrapped.
        cell = abs(float(lon[1] - lon[0])) if len(lon) > 1 else 0.0
        spans_globe = cell > 0 and abs(len(lon) * cell - 360.0) <= cell
        if not (spans_globe and lon[-1] > 180):
            raise ValueError(
                "wrap_longitude requires a global grid spanning ~360° in the 0-360 longitude "
                f"frame; got {len(lon)} columns covering "
                f"{float(lon[0]):g}..{float(lon[-1]):g}°."
            )

        src = self._ds.raster
        n_columns = src.RasterXSize
        first_to_translated = int(np.nonzero(lon > 180)[0][0])
        gt = list(src.GetGeoTransform())
        gt[0] = self._ds.top_left_corner[0] - 180

        # Route to the lazy VRT only when the source is referenceable by a real on-disk path
        # (a plain file). In-memory views — e.g. a NetCDF variable via AsClassicDataset — report the
        # backing file in GetFileList() but expose no usable description for a VRT SourceFilename, so
        # they take the eager path.
        description = src.GetDescription()
        # Path.exists() returns False (it never raises) for a non-path description — an empty
        # in-memory view or a `NETCDF:"file":var` subdataset string — so those take the eager path.
        is_file_backed = bool(description) and Path(description).exists()

        if is_file_backed:
            # A — lazy: file-backed source, roll columns via a two-source VRT (no data read).
            dst = self._wrap_longitude_vrt(src, first_to_translated, gt)
        else:
            # B — eager: in-memory source has no filename for a VRT, so materialise once via
            # CreateCopy (which preserves all metadata) and roll the columns in place, reading the
            # cheap in-memory copy instead of re-reading the source a second time.
            dst = gdal.GetDriverByName("MEM").CreateCopy("", src, 0)
            order = list(range(first_to_translated, n_columns)) + list(
                range(0, first_to_translated)
            )
            for band in range(src.RasterCount):
                gdal_band = dst.GetRasterBand(band + 1)
                gdal_band.WriteArray(gdal_band.ReadAsArray()[:, order])
            dst.SetGeoTransform(gt)
        undeclared = self._undeclared_crs()
        if undeclared:
            dst.SetProjection(undeclared)
        return self._ds.__class__(dst)

    @staticmethod
    def _wrap_longitude_vrt(src, first_to_translated: int, gt: list) -> gdal.Dataset:
        """Build a lazy two-source VRT that rolls 0-360 columns to -180-180 without reading data.

        Each band gets two ``SimpleSource`` entries that reference the source file by an absolute path:
        the columns ``>= first_to_translated`` (longitudes > 180, i.e. the western hemisphere in the
        -180/180 frame) are mapped to the front, and the remaining columns follow. The source
        projection, dataset metadata, and per-band no-data values are carried across. Reads against the
        returned VRT are deferred to the backing file, so no pixel data is read here.

        Args:
            src (gdal.Dataset):
                The file-backed source dataset (its ``GetDescription()`` must be a resolvable path).
            first_to_translated (int):
                Index of the first column whose longitude exceeds 180; the split point of the roll.
            gt (list):
                The destination geotransform (the source geotransform with its top-left x set to -180).

        Returns:
            gdal.Dataset:
                An in-memory VRT dataset that lazily rolls the columns when read.
        """
        n_columns, n_rows, n_bands = src.RasterXSize, src.RasterYSize, src.RasterCount
        right_width = n_columns - first_to_translated
        # Use an absolute path so the in-memory VRT resolves the source regardless of CWD; leave
        # non-path descriptions (e.g. `NETCDF:"file":var` subdatasets) untouched.
        description = src.GetDescription()
        source_name = (
            str(Path(description).resolve())
            if Path(description).exists()
            else description
        )
        source_name = escape(source_name)

        vrt = gdal.GetDriverByName("VRT").Create("", n_columns, n_rows, 0)
        vrt.SetGeoTransform(gt)
        projection = src.GetProjection()
        if projection:
            vrt.SetProjection(projection)
        vrt.SetMetadata(src.GetMetadata())

        def simple_source(
            band_index: int, src_x_off: int, dst_x_off: int, width: int
        ) -> str:
            dtype = gdal.GetDataTypeName(src.GetRasterBand(band_index).DataType)
            return (
                f"<SimpleSource>"
                f'<SourceFilename relativeToVRT="0">{source_name}</SourceFilename>'
                f"<SourceBand>{band_index}</SourceBand>"
                f'<SourceProperties RasterXSize="{n_columns}" RasterYSize="{n_rows}" '
                f'DataType="{dtype}"/>'
                f'<SrcRect xOff="{src_x_off}" yOff="0" xSize="{width}" ySize="{n_rows}"/>'
                f'<DstRect xOff="{dst_x_off}" yOff="0" xSize="{width}" ySize="{n_rows}"/>'
                f"</SimpleSource>"
            )

        for band_index in range(1, n_bands + 1):
            source_band = src.GetRasterBand(band_index)
            vrt.AddBand(source_band.DataType)
            vrt_band = vrt.GetRasterBand(band_index)
            no_data = source_band.GetNoDataValue()
            if no_data is not None:
                vrt_band.SetNoDataValue(no_data)
            vrt_band.SetMetadataItem(
                "source_0",
                simple_source(band_index, first_to_translated, 0, right_width),
                "new_vrt_sources",
            )
            vrt_band.SetMetadataItem(
                "source_1",
                simple_source(band_index, 0, right_width, first_to_translated),
                "new_vrt_sources",
            )
        return vrt

    @stamps_history()
    def resample(
        self,
        cell_size: int | float | tuple[float, float],
        method: str = DEFAULT_RESAMPLING,
    ) -> Dataset:
        """Resample a raster to a new cell size.

        Resample the raster to `cell_size` using the requested interpolation method, keeping the
        existing CRS and extent. A raster without a CRS stays without one. Returns a new in-memory
        Dataset; the source is left unchanged.

        The warp moves the stored values into bands of the source's own type, so a CF-packed raster
        (`scale_factor` / `add_offset`) keeps its packing on the result and reads back in the same
        physical units.

        Args:
            cell_size (int | float | tuple):
                New cell size to resample the raster to, in the units of the raster CRS. A scalar
                applies to both axes (square cells); an `(x_res, y_res)` pair gives non-square
                cells (e.g. `(2.0, 1.0)` for 2° longitude by 1° latitude).
            method (str):
                Resampling method, case-insensitive. Default is "nearest neighbor". Allowed values: "nearest"
                (alias "nearest neighbor"), "bilinear", "cubic", "cubic_spline", "lanczos", "average",
                "mode", "max", "min", "med", "q1", "q3", "sum", and "rms" (the GDAL warp algorithms;
                "sum"/"rms" need GDAL >= 3.1/3.3). Note: the aggregating algorithms ("average", "mode",
                "med", "q1", "q3", "sum", "rms") are not no-data-aware on this warp path — no-data cells
                inside a resampling kernel are mixed into the result. Prefer "nearest" on rasters that
                carry a no-data marker.

        Returns:
            Dataset:
                A new resampled Dataset.

        Raises:
            TypeError: If `method` is not a string.
            ValueError: If `method` is not one of the supported interpolation methods.

        Examples:
            - Create a 4-band 10×10 dataset at lon/lat (0, 0) with a 0.05° cell size, then resample to a
              coarser 0.1° cell. Halving the resolution halves the row/column count in each dimension
              (10 → 5), and the source CRS and band count carry through unchanged:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.rand(4, 10, 10)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> (dataset.rows, dataset.columns, dataset.band_count)
              (10, 10, 4)
              >>> resampled = dataset.spatial.resample(cell_size=0.1)
              >>> (resampled.rows, resampled.columns, resampled.band_count, resampled.epsg)
              (5, 5, 4, 4326)
              >>> resampled.geotransform[1]
              0.1

              ```
              ![resample-source](./../../_images/dataset/resample-source.png)
              ![resample-new](./../../_images/dataset/resample-new.png)

            - A raster on an index grid has no CRS, and the result has none either:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> grid = Dataset.from_array(
              ...     np.arange(16.0).reshape(4, 4),
              ...     geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=None),
              ... )
              >>> larger = grid.spatial.resample(2.0)
              >>> larger.io.read_array().tolist()
              [[5.0, 7.0], [13.0, 15.0]]
              >>> larger.crs
              ''

              ```
        """
        resampling_method: int = resolve_resampling(method)
        # cell_size may be a scalar (square) or an (x_res, y_res) pair (non-square output).
        x_res, y_res = _resolve_resolution(cell_size)

        # A raster may have no CRS. That is no obstacle to a new cell size, which moves nothing to
        # another CRS, but GDAL cannot write the WKT of an empty SpatialReference (#2141). A NetCDF
        # variable may know its CRS as an EPSG code only, as after `set_crs`: the view behind it does
        # not keep the text (#588).
        wkt = ""
        if self._ds.crs:
            wkt = sr_from_wkt(self._ds.crs).ExportToWkt()
        elif self._ds.epsg:
            wkt = sr_from_epsg(self._ds.epsg).ExportToWkt()

        ulx = self._ds.geotransform[0]
        uly = self._ds.geotransform[3]
        # transform the right lower corner point
        lrx = self._ds.geotransform[0] + self._ds.geotransform[1] * self._ds.columns
        lry = self._ds.geotransform[3] + self._ds.geotransform[5] * self._ds.rows

        # The shared affine home, which scales ALL FOUR resolution and rotation terms.
        # Scaling only `gt[1]` and `gt[5]` by hand left the shear at its source value, so
        # on a skewed grid the output cells were placed wrong and the footprint shrank --
        # 21.7% of a sheared raster's bounding-box area, silently.
        source = GeoTransform(*self._ds.geotransform)
        new_geo = tuple(
            source.scaled(
                x_res / abs(source.pixel_width), y_res / abs(source.pixel_height)
            )
        )
        # The shared extent-to-size home, for its floor of one pixel: the hand-rolled
        # round produced a zero-length axis for a factor coarser than the extent, and
        # GDAL then raised "Invalid block dimension : 0 * 1".
        cols, rows = grid_size(
            abs(lrx - ulx), abs(uly - lry), (x_res, y_res), max_px=None
        )
        dtype = self._ds.gdal_dtype[0]
        bands = self._ds.band_count
        flags = self._ds.raster.GetRasterBand(1).GetMaskFlags()
        # A band without a value to spare has its empty cells in a mask.
        masked = flags == gdal.GMF_PER_DATASET and set(self._ds.no_data_value) == {None}

        dst_obj = self._ds.__class__._build_dataset(
            cols,
            rows,
            bands,
            dtype,
            new_geo,
            wkt,
            None if masked else self._ds.no_data_value,
        )
        carry_alpha(self._ds.raster, dst_obj.raster)
        gdal.ReprojectImage(
            self._ds.raster,
            dst_obj.raster,
            wkt,
            wkt,
            resampling_method,
        )
        if masked:
            self._mask_the_empty_cells(
                self._ds.raster, dst_obj.raster, wkt, wkt, resampling_method
            )
        # `ReprojectImage` moves the stored counts onto the new grid and `_build_dataset`
        # made the destination at the source's own type, so this is a byte-copy and has
        # to hand the recipe on with them. Without it a packed raster comes out of
        # `resample` as bare counts -- the hundredfold error #1124 was filed about.
        carry_packing(self._ds.raster, dst_obj.raster)

        return dst_obj

    def _reproject_with_ReprojectImage(
        self,
        dst_sr: osr.SpatialReference,
        method: int = gdal.GRA_NearestNeighbour,
    ) -> Dataset:
        """Reproject the dataset by deriving an extent from corner reprojection.

        Drives the alignment-preserving branch of :meth:`to_crs` — chosen by
        ``maintain_alignment=True``. Reprojects the source corners through
        :func:`pyramids.base.crs.reproject_coordinates` to compute the output
        extent, measures the X/Y cell-step independently (so a non-square
        output aspect is honoured), allocates the destination raster, and
        finally runs :func:`gdal.ReprojectImage` to fill it.

        Both source and destination spatial references are normalised to
        ``OAMS_TRADITIONAL_GIS_ORDER`` before the identity check -- the
        destination on a clone, so a caller's SRS is not mutated. This lets
        :meth:`osr.SpatialReference.IsSame` report semantic equality even when
        the two SRSes were built from different axis-order strategies (the
        common case: a ``sr_from_wkt(self._ds.crs)`` source + a
        ``sr_from_user_input`` target), which is what enables the same-CRS
        shortcut to actually fire. See issue #418 for the underlying bug.

        For a geographic source whose left edge sits past longitude 180, the
        edge is shifted into the western hemisphere (``- 360``) before
        reprojection so the corner-derived extent does not collapse across
        the dateline.

        Args:
            dst_sr: Target spatial reference. Any axis-mapping strategy is
                accepted: the function normalises both sides, on a clone, so
                the object passed in is never mutated. Built from
                ``_Spatial.to_crs(..., maintain_alignment=True)`` via
                :func:`pyramids.base.crs.sr_from_user_input`, but callers may
                pass any pre-built SRS.
            method: GDAL resampling algorithm constant (e.g.
                ``gdal.GRA_NearestNeighbour``, ``gdal.GRA_Bilinear``,
                ``gdal.GRA_Cubic``). Resolve a method *name* through
                :func:`pyramids.base._resampling.resolve_resampling` when calling
                from outside :meth:`to_crs`.

        Returns:
            Dataset: A new ``Dataset`` covering the reprojected extent. Cell
            size equals the corner-derived per-axis cell-step on the target
            CRS; row and column counts are derived from the extent / cell-step
            ratio (so the output shape is approximately, not exactly, the
            source shape — corner-sampled spacings are accurate for affine
            reprojections and approximate for footprints spanning large
            latitude ranges, where the gdal.Warp path is preferred).

        Examples:
            - Identity reprojection: passing the source's own CRS hits the
              ``IsSame`` shortcut and preserves the source geotransform
              bit-exactly. Use the public :meth:`to_crs` facade rather than
              calling this private method directly:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.ones((5, 5), dtype=np.float32)
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     no_data_value=-9999.0,
                ...     geo_ref=GeoReference(top_left_corner=(10.0, 50.0), cell_size=0.5, epsg=4326),
                ... )
                >>> result = ds.spatial.to_crs(4326, maintain_alignment=True)
                >>> result.geotransform == ds.geotransform
                True
                >>> (result.rows, result.columns) == (ds.rows, ds.columns)
                True

                ```
            - Cross-CRS alignment-preserving reproject: 4326 → 3857 keeps the
              source row/column count and changes the cell size to metres.
              At 60°N the longitudinal cell size is roughly half the
              latitudinal cell size, so the output is non-square:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> arr = np.ones((10, 10), dtype=np.float32)
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     no_data_value=-9999.0,
                ...     geo_ref=GeoReference(top_left_corner=(10.0, 60.5), cell_size=0.1, epsg=4326),
                ... )
                >>> result = ds.spatial.to_crs(3857, maintain_alignment=True)
                >>> result.epsg
                3857
                >>> abs(result.geotransform[5]) > abs(result.geotransform[1])
                True

                ```

        See Also:
            - :meth:`Spatial.to_crs`: Public facade that picks this method
              when ``maintain_alignment=True`` and routes through
              :func:`gdal.Warp` otherwise.
            - :func:`pyramids.base.crs.reproject_coordinates`: Reprojects the
              corner / step coordinate pairs used to derive the destination
              extent and cell size.
        """
        src_gt = self._ds.geotransform
        src_x = self._ds.columns
        src_y = self._ds.rows

        src_sr = sr_from_wkt(self._ds.crs)
        # Normalise to traditional GIS axis order (lon/easting first). sr_from_wkt
        # preserves GDAL's default OAMS_AUTHORITY_COMPLIANT order, which is
        # lat-first for geographic CRSes; dst_sr comes from sr_from_user_input,
        # which always uses traditional order. Aligning both sides here lets
        # IsSame() report semantic equality (instead of WKT-byte equality, which
        # fails for two SRSes that differ only in axis-mapping strategy — #418)
        # and removes any axis-order surprise from downstream reprojection math.
        src_sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        # The destination too, on a clone so a caller's pre-built SRS is not
        # mutated. `IsSame` *is* axis-mapping sensitive for a geographic CRS
        # (`IGNORE_DATA_AXIS_TO_SRS_AXIS_MAPPING` defaults to `NO`), so
        # normalising only the source left the identity check unable to fire
        # for a `dst_sr` built any way other than `sr_from_user_input` --
        # `sr_from_epsg(4326)` against a WGS 84 source reprojected the raster
        # into its own CRS, which is #418 verbatim. The in-repo caller happens
        # to use `sr_from_user_input`, so this was a promise the docstring made
        # and the code kept only by luck.
        dst_sr = dst_sr.Clone()
        dst_sr.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        src_wkt = src_sr.ExportToWkt()
        dst_wkt = dst_sr.ExportToWkt()
        # Compared as live OSR objects rather than through `crs_equal`. Both
        # operands are already normalised to traditional order above, which is
        # the premise that would make the shared helper equivalent -- but it
        # re-parses each side through pyproj and answers False when pyproj
        # refuses one. A locally-defined PROJCS that GDAL accepts and pyproj
        # does not would then compare unequal to itself, and this method would
        # reproject a raster into its own CRS instead of taking the identity
        # branch. GDAL has already parsed both; asking it again cannot fail.
        same_crs = bool(src_sr.IsSame(dst_sr))

        if not same_crs:
            # In a geographic source whose longitudes wrap past 180, shift the
            # left edge into the western hemisphere before reprojecting so the
            # corner-derived extent does not collapse across the dateline.
            west_edge = (
                src_gt[0] - 360
                if src_sr.IsGeographic() and src_gt[0] > 180
                else src_gt[0]
            )
            xs = [west_edge, west_edge + src_gt[1] * src_x]
            ys = [src_gt[3], src_gt[3] + src_gt[5] * src_y]
            [ulx, lrx], [uly, lry] = reproject_coordinates(
                xs, ys, from_crs=src_wkt, to_crs=dst_wkt
            )
        else:
            ulx = src_gt[0]
            uly = src_gt[3]
            lrx = src_gt[0] + src_gt[1] * src_x
            lry = src_gt[3] + src_gt[5] * src_y

        # measure the X and Y cell-size separately by reprojecting a
        # one-pixel step on each axis. The previous code only stepped
        # X (passing `ys = [src_gt[3], src_gt[3]]`) and reused the X
        # spacing for Y, which forced square output pixels and
        # silently squashed non-square reprojections (e.g. 4326 →
        # 3857 at non-zero latitude). Corner-sampled spacings are
        # exact for affine transforms (UTM ↔ lat-lon, equal-area)
        # and approximate for footprints spanning large latitude
        # ranges where local pixel size varies — for those cases
        # route through the gdal.Warp path in `Spatial.to_crs`.
        x_pair_xs = [src_gt[0], src_gt[0] + src_gt[1]]
        x_pair_ys = [src_gt[3], src_gt[3]]
        y_pair_xs = [src_gt[0], src_gt[0]]
        y_pair_ys = [src_gt[3], src_gt[3] + src_gt[5]]

        if not same_crs:
            # x_pair_xs and x_pair_ys are horizontally spaced by the cell size, after reprojection gives the cell size
            # in x
            new_x_xs, _ = reproject_coordinates(
                x_pair_xs,
                x_pair_ys,
                from_crs=src_wkt,
                to_crs=dst_wkt,
                precision=6,
            )
            # y_pair_xs and y_pair_ys are vertically spaced by the cell size, after reprojection gives the cell size
            # in y
            _, new_y_ys = reproject_coordinates(
                y_pair_xs,
                y_pair_ys,
                from_crs=src_wkt,
                to_crs=dst_wkt,
                precision=6,
            )
        else:
            new_x_xs = x_pair_xs
            new_y_ys = y_pair_ys

        x_spacing = np.abs(new_x_xs[0] - new_x_xs[1])
        y_spacing = np.abs(new_y_ys[0] - new_y_ys[1])

        # `grid_size` for the floor of one pixel, as `resample` above uses it: the
        # hand-rolled round produced a zero-length axis for a coarse enough step.
        cols, rows = grid_size(
            abs(lrx - ulx), abs(uly - lry), (x_spacing, y_spacing), max_px=None
        )

        dtype = self._ds.gdal_dtype[0]
        # NOT `GeoTransform.scaled` here, unlike `resample`. `scaled` is a
        # right-multiplied decimation -- it pairs `row_rotation` with the ROW factor,
        # because `row_rotation` is dx/drow. Reprojection is a left-multiplied unit
        # conversion instead: each term is re-expressed in the target CRS's units along
        # its OWN output axis, so `row_rotation` (an x-displacement) scales with x. Using
        # `scaled` here swapped the two factors, giving shear wrong by 1/cos(lat) on one
        # axis and cos(lat) on the other. The terms were previously passed through in
        # source units, which was worse, so this is the first correct form.
        row_rotation = src_gt[2] * x_spacing / abs(src_gt[1])
        column_rotation = src_gt[4] * y_spacing / abs(src_gt[5])
        new_geo = (
            ulx,
            x_spacing,
            row_rotation,
            uly,
            column_rotation,
            np.sign(src_gt[-1]) * y_spacing,
        )
        # The new grid starts out filled with the value that marks its empty cells, and the
        # warp leaves it in the cells that the raster does not reach.
        fills, masked = self._empty_cell_marks()
        dst_obj = self._ds.__class__._build_dataset(
            cols,
            rows,
            self._ds.band_count,
            dtype,
            new_geo,
            dst_sr.ExportToWkt(),
            None if masked else (fills or self._ds.no_data_value),
        )
        carry_alpha(self._ds.raster, dst_obj.raster)
        gdal.ReprojectImage(
            self._ds.raster,
            dst_obj.raster,
            src_sr.ExportToWkt(),
            dst_sr.ExportToWkt(),
            method,
        )
        if masked:
            self._mask_the_empty_cells(
                self._ds.raster, dst_obj.raster, src_wkt, dst_wkt, method
            )
        # `ReprojectImage` moves the stored counts onto the new grid and `_build_dataset`
        # made the destination at the source's own type, so this is a byte-copy and has
        # to hand the recipe on with them. Without it a packed raster comes out of
        # `to_crs(maintain_alignment=True)` as bare counts -- the hundredfold error #1124 was filed about.
        carry_packing(self._ds.raster, dst_obj.raster)
        return dst_obj

    def fill_gaps(
        self, mask, src_array: np.ndarray, fills: list | None = None
    ) -> np.typing.NDArray:
        """Fill gaps in src_array using nearest neighbors where mask indicates valid cells.

        Args:
            mask (Dataset | np.ndarray):
                Mask dataset or array used to determine valid cells. A mask raster is read in
                stored units (`unpack=False`), since its absent cells are found by its stored
                no-data sentinel.
            src_array (np.ndarray):
                Source array whose gaps will be filled, in stored units -- `crop` reads it with
                `unpack=False` -- because the gaps are matched against a stored sentinel.
            fills (list | None):
                The value each band's absent cells actually hold. `crop`
                resolves this before stamping it into `src_array`, and it is
                not always the source's declaration -- a band that declares
                `NaN` on an integer dtype, or nothing at all, holds a derived
                value instead. Locating the gaps by the declaration would then
                match nothing on an integer array and quietly fill none of
                them. `None` falls back to the declaration, which is right for
                every caller that has not written a fill of its own.

        Returns:
            np.ndarray: The source array with gaps filled where applicable.
        """
        gap_value = self._ds.no_data_value[0] if fills is None else fills[0]
        # align function only equate the no of rows and columns only
        # match no_data_value inserts no_data_value in src raster to all places like mask
        # still places that has no_data_value in the src raster, but it is not no_data_value in the mask
        # and now has to be filled with values
        # compare no of element that is not no_data_value in both rasters to make sure they are matched
        # if both inputs are rasters
        # read_array() is called with no chunks=, so it always returns a plain
        # ndarray here (the dask.Array arm of ArrayLike is unreachable).
        # `unpack=False`: a mask is read to locate its absent cells, and the sentinel
        # they are matched against is a stored value.
        # `squeeze=True` keeps the classic flattened `(bands, rows, cols)` this band-wise
        # count comparison expects, not the dimension-preserving default (#1241).
        mask_array = cast(
            np.typing.NDArray, mask._read_array(unpack=False, squeeze=True)
        )
        mask_noval = mask.no_data_value[0]

        if isinstance(mask, RasterBase) and isinstance(self._ds, RasterBase):
            src_no_data = is_no_data(src_array, gap_value)
            mask_no_data = is_no_data(mask_array, mask_noval)
            elem_src = src_array.size - np.count_nonzero(src_array[src_no_data])
            elem_mask = mask_array.size - np.count_nonzero(mask_array[mask_no_data])

            # Cells that are out-of-domain in src but in-domain in mask
            # need to be interpolated from neighbors.
            if elem_mask > elem_src:
                gap_rows, gap_cols = np.nonzero(src_no_data & ~mask_no_data)
                src_array = _Vector._nearest_neighbour(
                    src_array,
                    gap_value,
                    gap_rows.tolist(),
                    gap_cols.tolist(),
                )
        return src_array

    def _assert_crop_aligned(
        self, mask: gdal.Dataset | np.ndarray, row: int, col: int
    ) -> None:
        """Raise if source and mask differ in size, grid origin/cell size, or CRS."""
        if row != self._ds.rows or col != self._ds.columns:
            raise ValueError(
                "Two rasters have different number of columns or rows, please resample or match both rasters"
            )
        if isinstance(mask, RasterBase):
            # `cell_size` is a magnitude by definition -- a size cannot be
            # negative -- so on its own it no longer distinguishes a grid from
            # its mirror. Two rasters sharing a top-left corner and a cell
            # magnitude can run in opposite directions and cover disjoint
            # ground, and this is a co-registration check, so the axis
            # directions are compared as well.
            #
            # Only the directions, not the whole transform: the y resolutions
            # of two co-registered rasters legitimately differ here (the
            # Sentinel fixtures this guard has always accepted have the same
            # pixel width and different pixel heights), and tightening that is
            # a separate decision from catching a mirror.
            source_gt = self._ds.geotransform
            mask_gt = mask.geotransform
            flipped = math.copysign(1.0, source_gt[1]) != math.copysign(
                1.0, mask_gt[1]
            ) or math.copysign(1.0, source_gt[5]) != math.copysign(1.0, mask_gt[5])
            if (
                self._ds.top_left_corner != mask.top_left_corner
                or self._ds.cell_size != mask.cell_size
                or flipped
            ):
                raise ValueError(
                    "the location of the upper left corner of both rasters is not the same or cell size is "
                    "different please match both rasters first "
                )
            if mask.epsg != self._ds.epsg:
                raise ValueError(
                    "Dataset A & B are using different coordinate systems please reproject one of them to "
                    "the other raster coordinate system"
                )

    def _crop_fill_values(
        self, looked_in: Dataset | None = None, *, for_a_warp: bool = False
    ) -> list:
        """The value each band writes into the cells a mask excludes.

        Cropping asks a different question from "what sentinel does this band
        declare". The declaration may honestly be *none* -- an integer band
        cannot store `NaN`, and nothing fabricates one on its behalf -- but a
        rectangular array has no way to hold an absent cell, so the excluded
        ones still need a number.

        Where the band declares a storable sentinel, that is the number. Where
        it declares one it cannot store (`NaN` on an integer band) or declares
        none at all, one is derived **against the data**: the first candidate
        that fits the dtype and occurs nowhere in the band, so no real
        observation is reclassified as a gap. The caller then declares it on
        the cropped output, which is what makes the fill honest rather than a
        guess -- the result says which cells are absent instead of leaving a
        bare `0` or a fabricated maximum indistinguishable from data.

        Deriving for a band that declares *nothing* is not inventing a property
        the data lacked: the crop is what makes those cells absent, so
        recording it describes what the operation did. What it replaces was
        collide-or-crash. Only a *multi-band* `uint16` / `uint32` crop
        completed at all, by leaning on the unsigned substitution:
        `_check_no_data_value` turned the band's `None` into 65535, wrote it
        into the excluded cells and declared it, putting every genuinely-65535
        cell of the band out of domain -- the defect this issue is about. Every
        other integer case, single- and multi-band alike, raised `TypeError` on
        the assignment.

        A band whose sentinel is storable costs nothing to resolve -- the
        answer is that sentinel, and the data is never read. Nor is a floating
        band, whose answer is always `NaN`. A band that needs a derived fill is
        asked for its range first, which GDAL streams; only when every
        candidate falls *inside* that range do the bands that need one have to
        be read, one at a time.

        Bands of one type that need a derived value get the same one, free in all
        of them. A NetCDF variable keeps one no-data value for all of its bands,
        and so does a GeoTIFF, so a value of its own for each band would not
        survive either.

        Args:
            looked_in: A view of the part of the raster that the result is made from,
                with the same bands. A derived value has to be free there only. The
                whole raster when `None`.
            for_a_warp: Whether GDAL writes the values, and not numpy. They reach a
                warp as a C double, so a derived value has to survive one.

        Returns:
            list: One fill value per band, each storable in that band's dtype.

        Raises:
            NoDataValueError: A band holds every candidate sentinel, so nothing
                is free to mark its absent cells with.
        """
        declared = self._ds.no_data_value
        source = self._ds if looked_in is None else looked_in
        kinds = [np.dtype(kind) for kind in self._ds.numpy_dtype]
        fills: list[Any] = [None] * self._ds.band_count
        undecided: dict[np.dtype, list[int]] = {}
        for band, (value, kind) in enumerate(zip(declared, kinds)):
            if fits_dtype(value, kind):
                fills[band] = value
            elif np.issubdtype(kind, np.floating):
                # `NaN`, always, and without asking whether the band already
                # holds one. A cell the crop excludes and a cell that was
                # already `NaN` are both "no measurement", so a band carrying
                # its own gaps is not a collision to route around -- treating
                # it as one hands the band `-9999` instead and turns those
                # pre-existing gaps into data. `_Analysis._resolve_no_data`
                # settles the floating case the same way, and it is what this
                # path wrote before the fill was derived at all.
                fills[band] = np.nan
            else:
                undecided.setdefault(kind, []).append(band)
        for kind, bands in undecided.items():
            # One value for the bands of one type. A NetCDF variable has one no-data
            # value for all of its bands, and so has a GeoTIFF.
            fill = self._free_in_all(bands, kind, source, for_a_warp)
            if fill is None:
                numbers = ", ".join(str(band + 1) for band in bands)
                raise NoDataValueError(
                    f"every candidate sentinel is in use in band {numbers} of this "
                    f"{kind.name} raster, so no value is free to mark a cell as "
                    "absent; declare a no-data value the data does not use before "
                    "cropping, or store it in a wider dtype"
                )
            for band in bands:
                fills[band] = fill
        # As a scalar of the band's own dtype, so a derived fill and a
        # declared one are the same kind of thing to every consumer.
        return [self._ds.numpy_dtype[band](fill) for band, fill in enumerate(fills)]

    def _free_in_all(
        self, bands: list[int], kind: np.dtype, source: Dataset, for_a_warp: bool
    ) -> Any:
        """The first candidate sentinel that none of several bands holds.

        The range of the bands answers first (:meth:`_band_range`): a value below
        every minimum or above every maximum occurs in none of them, and GDAL
        streams that. The `uint8` DEM whose values stop at 7 gets its `255`
        here, and never reads. Only when every candidate lies inside the range,
        or a mask keeps GDAL from seeing all of a band, are the bands read, one
        at a time.

        Args:
            bands: Zero-based indices of the bands, which are all of type `kind`.
            kind: Their numpy dtype.
            source: The raster, or the part of it, to look in.
            for_a_warp: See :meth:`_crop_fill_values`.

        Returns:
            Any: The value, or `None` when the bands use every value that could serve.
        """
        candidates = no_data_candidates(kind)
        barred = [
            candidate
            for candidate in candidates
            if for_a_warp and not _survives_a_c_double(candidate)
        ]
        ranges = [self._band_range(band, source) for band in bands]
        limits = [limit for limit in ranges if limit is not None]
        fill = None
        if len(limits) == len(bands):
            fill = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate not in barred
                    and all(not low <= candidate <= high for low, high in limits)
                ),
                None,
            )
        if fill is None:
            # Which cells hold the candidates can only be answered by looking.
            # `unpack=False`: the sentinel has to fit the stored dtype and be
            # free of the stored values, which is what gets written. The values
            # that a warp cannot carry count as held.
            held = [
                np.unique(source.io.read_array(band=band, unpack=False))
                for band in bands
            ]
            fill = free_no_data(
                kind, [], np.concatenate([*held, np.array(barred, dtype=kind)])
            )
        return fill

    def _band_range(
        self, band: int, looked_in: Dataset | None = None
    ) -> tuple[float, float] | None:
        """The least and the greatest value of a band, when GDAL sees all of its cells.

        A value below the band's minimum or above its maximum occurs nowhere in
        it, and GDAL answers that from the band itself -- streaming it block by
        block in C, with no Python array of the whole thing and no widening of
        every cell to 8 bytes.

        That equivalence holds only while GDAL and pyramids are looking at the
        same cells. `ComputeRasterMinMax` skips whatever the band's mask marks
        invalid, and `Dataset.io.read_array` ignores masks entirely, so on a
        mask-banded or alpha-banded raster GDAL's range omits values the band
        genuinely holds -- and the fill derived from it would be one of them,
        which is the defect this whole path exists to avoid. The range is
        therefore given only when the mask says every cell counts. A band with
        an unstorable sentinel reports exactly that, since GDAL cannot register
        a `NaN` no-data on an integer band, so the case this was written for
        keeps its fast path.

        That matters most on the path this is called from. `_crop_aligned_tiled`
        exists so neither the full source nor the full destination is held in
        memory, and resolving the fill by materialising the band would have
        undone it for exactly the large rasters it was written to protect.

        Args:
            band: Zero-based index of the band.
            looked_in: The raster whose band is asked, when it is a part of this
                one. See :meth:`_crop_fill_values`.

        Returns:
            tuple[float, float] | None: `(minimum, maximum)`, or `None` when the
            range cannot be trusted (a mask or alpha band) or GDAL finds none.
            The caller then reads, which raises for a band that cannot be read.
        """
        source = self._ds if looked_in is None else looked_in
        raster_band = source.raster.GetRasterBand(band + 1)
        limits = None
        # A mask or alpha band hides cells from GDAL that `read_array`
        # returns, so its range is not an answer about this band.
        if raster_band.GetMaskFlags() == gdal.GMF_ALL_VALID:
            try:
                minimum, maximum = raster_band.ComputeRasterMinMax(False)
                limits = (minimum, maximum)
            except RuntimeError:
                # "No valid pixels": a 64-bit value that no C double holds marks cells
                # of a warped band that says that all of its cells count.
                limits = None
        return limits

    def _empty_cell_fills(self, window: Bbox | None = None) -> list | None:
        """The value that a warp writes into the cells it leaves without data, for each band.

        A warp seldom fills its box. A reprojected raster lies tilted inside it, and a crop
        leaves out what is outside the polygon. GDAL writes `0` into those cells, which reads
        as a measurement and is declared nowhere (#2171). So they get the no-data value of
        their band, and a band that declares none that it can store gets a value that it
        does not use, as in a crop with a raster mask (:meth:`_crop_fill_values`). The caller
        hands the values to the warp and declares them on the result.

        `None` leaves the warp alone. That is right when every band declares a value that it
        can store, because GDAL passes such a value on itself. `int64` and `uint64` are the
        exception: GDAL reports no no-data value for a warped band of these types, so they
        get their own value back (#2174). `None` is also the answer for a declared value
        beyond 2**53. It does not survive the C double that `-dstnodata` is parsed into, so
        the empty cells of such a band stay as GDAL fills them, and undeclared. And an image
        with an alpha band gets `None`: GDAL carries the alpha band over, and it is `0` in
        the cells that the warp leaves empty.

        Args:
            window: The bounds that the warp reads, when that is not the whole raster. A
                value has to be free there only. See :meth:`_part_within`.

        Returns:
            list | None: One value for each band, or `None` when none is needed.

        Raises:
            NoDataValueError: A band uses every value that could mark its empty cells.
        """
        declared = self._ds.no_data_value
        kinds = [np.dtype(kind) for kind in self._ds.numpy_dtype]
        stated = self._states_its_no_data()
        wide = any(kind.kind in "iu" and kind.itemsize == 8 for kind in kinds)
        fills = None
        if (stated and wide) or not (stated or has_alpha(self._ds.raster)):
            # Only whole numbers without a value are looked through, and only in the window.
            searched = any(
                np.issubdtype(kind, np.integer) and not fits_dtype(value, kind)
                for value, kind in zip(declared, kinds)
            )
            part = self._part_within(window) if searched else None
            fills = self._crop_fill_values(part, for_a_warp=True)
            if not all(_survives_a_c_double(fill) for fill in fills):
                fills = None
        return fills

    def _states_its_no_data(self) -> bool:
        """Whether every band declares a no-data value that it can store."""
        return all(
            fits_dtype(value, np.dtype(kind))
            for value, kind in zip(self._ds.no_data_value, self._ds.numpy_dtype)
        )

    def _empty_cell_marks(self, window: Bbox | None = None) -> tuple[list | None, bool]:
        """How a warp marks the cells that it leaves without data: by a value, or by a mask.

        A byte image can use all 256 values, and then none is free to mark a cell. A mask
        needs no value, so it marks the cells of such a raster instead, as in
        :func:`pyramids.dataset.merge.merge_rasters`. The bands share one mask, so a raster
        of which another band declares a value gets none: it is left to GDAL, which passes
        that value on.

        Args:
            window: See :meth:`_empty_cell_fills`.

        Returns:
            tuple[list | None, bool]: The values of :meth:`_empty_cell_fills`, and whether a
            mask has to mark the cells because a band has no value to spare.
        """
        fills, masked = None, False
        try:
            fills = self._empty_cell_fills(window)
        except NoDataValueError:
            masked = not any(
                fits_dtype(value, np.dtype(kind))
                for value, kind in zip(self._ds.no_data_value, self._ds.numpy_dtype)
            )
        return fills, masked

    def _part_within(self, window: Bbox | None) -> Dataset | None:
        """The cells of the raster that a crop to `window` reads, in memory.

        A value that marks the cells outside a polygon has to be free in the crop only.
        Looking for it there reads the crop, and not the whole of a raster that may be large
        or far away. The cells are read and not viewed: GDAL cannot open a view of a warp of
        a raster in memory, which is what `to_crs` gives.

        Args:
            window: `(west, south, east, north)` in the CRS of the raster, or `None`.

        Returns:
            Dataset | None: The cells that overlap `window`. `None` stands for the whole
            raster: there is no window, it misses the raster, or the grid is not north-up.
        """
        part = None
        geotransform = self._ds.raster.GetGeoTransform()
        if window is not None and GeoTransform(*geotransform).is_north_up:
            cells = Window.from_bounds(window, geotransform).crop(
                rows=self._ds.rows, cols=self._ds.columns
            )
            if cells is not None:
                stored = self._ds.io.read_array(
                    window=list(cells.to_read_args()), unpack=False, squeeze=True
                )
                part = _Spatial._base_dataset_class(self._ds.__class__).from_array(
                    stored,
                    geo_ref=GeoReference(geo=cells.transform(geotransform), epsg=None),
                    no_data_value=None,
                )
        return part

    @staticmethod
    def _mask_the_empty_cells(
        source: gdal.Dataset,
        target: gdal.Dataset,
        source_crs: str,
        target_crs: str,
        method: int,
    ) -> None:
        """Give a reprojected raster a mask of the cells that its source did not reach.

        The cells of the source that count are warped onto the grid of `target` by the same
        method as the values were, so the mask says where that warp wrote a value.

        Args:
            source: The raster that was reprojected. Its own mask is taken along.
            target: The result of :func:`gdal.ReprojectImage`, which gets the mask.
            source_crs: The CRS that the values were warped from, as WKT.
            target_crs: The CRS that they were warped to, as WKT.
            method: The resampling method of that warp.
        """
        memory = gdal.GetDriverByName("MEM")
        counted = memory.Create(
            "", source.RasterXSize, source.RasterYSize, 1, gdal.GDT_Byte
        )
        counted.SetGeoTransform(source.GetGeoTransform())
        counted.GetRasterBand(1).WriteArray(
            source.GetRasterBand(1).GetMaskBand().ReadAsArray()
        )
        reached = memory.Create(
            "", target.RasterXSize, target.RasterYSize, 1, gdal.GDT_Byte
        )
        reached.SetGeoTransform(target.GetGeoTransform())
        gdal.ReprojectImage(counted, reached, source_crs, target_crs, method)
        give_mask(target, reached.ReadAsArray() > 0)

    @staticmethod
    def _declare_fills(dst_obj: Any, fills: list) -> None:
        """Record the fill on each band of a warp result, without writing cells.

        `_Bands._set_no_data_value` would also `Fill()` the band, which a warped
        VRT refuses; only the declaration is wanted here, the pixels having
        been written by the warp itself.

        Args:
            dst_obj: The warp result to declare the fills on.
            fills: One fill value per band, in band order.
        """
        for index, fill in enumerate(fills):
            band = dst_obj.raster.GetRasterBand(index + 1)
            # The 64-bit integer types have their own accessors, and the plain
            # one raises for them rather than falling back.
            if band.DataType == gdal.GDT_Int64:
                band.SetNoDataValueAsInt64(int(fill))
            elif band.DataType == gdal.GDT_UInt64:
                band.SetNoDataValueAsUInt64(int(fill))
            else:
                band.SetNoDataValue(float(fill))
            # GDAL answers `GetMaskFlags` as before the value until the mask is asked for.
            band.GetMaskBand()
            dst_obj._no_data_value[index] = fill

    @staticmethod
    def _warp_nodata(fills: list | None) -> str | None:
        """Render per-band fills for `gdal.WarpOptions(dstNodata=...)`.

        The binding stringifies whatever it is given, so a Python list would
        reach GDAL as `"[255, 255]"`. GDAL wants one value per band, separated
        by spaces.

        An integer fill is rendered as an integer rather than through `float`,
        so nothing is lost on this side of the exchange. GDAL parses the text
        back into a C double regardless, which is why a fill that cannot
        survive that is filtered out before it reaches here -- rendering it
        faithfully would not have saved it.

        Args:
            fills: One fill value per band, or `None` for a warp that gets none.

        Returns:
            str | None: The `-dstnodata` argument, or `None` to leave it out.
        """
        rendered = []
        for fill in fills or ():
            if np.issubdtype(np.asarray(fill).dtype, np.integer):
                rendered.append(str(int(fill)))
            else:
                value = float(fill)
                rendered.append("nan" if np.isnan(value) else repr(value))
        return " ".join(rendered) or None

    def _apply_mask_nodata(
        self,
        src_array: np.ndarray,
        mask_no_data: np.ndarray,
        band_count: int,
        no_data_value: list,
    ) -> None:
        """Write the per-band fill value into the masked cells.

        `no_data_value` is resolved by the caller rather than here, so the
        tiled crop pays for it once instead of on every tile and both arms of
        the aligned crop write the value the output declares. See
        :meth:`_crop_fill_values` for why the fill is not simply the band's
        declared sentinel.

        Args:
            src_array: The source values, modified in place.
            mask_no_data: True where the mask excludes the cell.
            band_count: Number of bands in the source raster.
            no_data_value: One fill value per band.
        """
        if band_count > 1:
            for band in range(self._ds.band_count):
                src_array[band, mask_no_data] = no_data_value[band]
        else:
            src_array[mask_no_data] = no_data_value[0]

    def _write_bands(
        self, dst_obj: Any, src_array: np.ndarray, band_count: int
    ) -> None:
        """Write the (possibly multi-band) array into the destination raster."""
        if band_count > 1:
            for band in range(band_count):
                dst_obj.raster.GetRasterBand(band + 1).WriteArray(src_array[band, :, :])
        else:
            dst_obj.raster.GetRasterBand(1).WriteArray(src_array)

    def _crop_aligned(
        self,
        mask: gdal.Dataset | np.ndarray,
        mask_noval: int | float | None = None,
        fill_gaps: bool = False,
    ) -> Dataset:
        """Clip/crop by matching the nodata layout from mask to the source raster.

        Both rasters must have the same dimensions (rows and columns). Use MatchRasterAlignment prior to this
        method to align both rasters.

        Args:
            mask (Dataset | np.ndarray):
                Mask raster to get the location of the NoDataValue and where it is in the array.
            mask_noval (int | float, optional):
                In case the mask is a numpy array, the mask_noval has to be given.
            fill_gaps (bool):
                Whether to fill gaps after cropping. Default is False.

        Returns:
            Dataset:
                The raster with NoDataValue stored in its cells exactly the same as the source raster.
        """
        if isinstance(mask, RasterBase):
            mask_gt = mask.geotransform
            row = mask.rows
            col = mask.columns
            mask_noval = mask.no_data_value[0]
        elif isinstance(mask, np.ndarray):
            if mask_noval is None:
                raise ValueError(
                    "You have to enter the value of the no_val parameter when the mask is a numpy array"
                )
            row, col = mask.shape
        else:
            raise TypeError(
                "The second parameter 'mask' has to be either gdal.Dataset or numpy array"
                f"given - {type(mask)}"
            )

        band_count = self._ds.band_count
        src_sref = sr_from_wkt(self._ds.crs)

        self._assert_crop_aligned(mask, row, col)

        # No path -> in-memory, which is what driver="MEM" used to say explicitly.
        dst = self._ds.__class__._create_dataset(
            col, row, band_count, self._ds.gdal_dtype[0]
        )
        # if the mask is a numpy array there's no geotransform / CRS
        # to copy from it; fall back to the source raster's because
        # the contract requires both rasters to be already aligned.
        if isinstance(mask, RasterBase):
            dst.SetGeoTransform(mask_gt)
            dst.SetProjection(mask.crs)
        else:
            dst.SetGeoTransform(self._ds.geotransform)
            dst.SetProjection(src_sref.ExportToWkt())

        dst_obj = self._ds.__class__(dst)
        # `dst` was created at the source's own GDAL type and is filled with the
        # source's stored counts (both read paths below ask for them with
        # `unpack=False`), so it has to declare the recipe for reading them back.
        carry_packing(self._ds.raster, dst)
        # The cropped output declares the value its masked cells actually hold,
        # which is not always the source's: a band whose sentinel is unstorable
        # (`NaN` on an integer band) has one derived against its data, and the
        # result has to say so or those cells read back as ordinary numbers.
        fills = self._crop_fill_values()
        dst_obj._set_no_data_value(fills)

        # Apply the mask's no-data layout tile by tile for the raster-mask,
        # no-gap-fill case, so neither the full source (all bands) nor the full
        # mask is ever materialised at once (#969). The mask-apply is purely
        # per-pixel, so the tiled result is byte-identical to the whole-array
        # path. The numpy-array mask (already in memory) and the gap-filling
        # path (which interpolates across the whole array) stay eager below.
        if isinstance(mask, RasterBase) and not fill_gaps:
            self._crop_aligned_tiled(mask, mask_noval, dst_obj, band_count, fills)
            return dst_obj

        # read_array() is called with no chunks=, so it always returns a plain
        # ndarray here (the dask.Array arm of ArrayLike is unreachable).
        # `unpack=False` on both: `dst` holds the source's own GDAL type, so the
        # physical values of a packed band would be truncated on the way in, and the
        # fills stamped over the masked cells are stored sentinels.
        if isinstance(mask, RasterBase):
            mask_array = cast(
                np.typing.NDArray,
                cast("Dataset", mask)._read_array(band=0, unpack=False),
            )
        else:
            mask_array = mask.copy()
        # `squeeze=True` keeps the classic flattened `(bands, rows, cols)` this band-wise
        # mask-and-write path expects, not the dimension-preserving default (#1241).
        src_array = cast(
            np.typing.NDArray, self._ds.io.read_array(unpack=False, squeeze=True)
        )

        mask_no_data = is_no_data(mask_array, mask_noval)
        self._apply_mask_nodata(src_array, mask_no_data, band_count, fills)

        if fill_gaps:
            src_array = self.fill_gaps(mask, src_array, fills)

        self._write_bands(dst_obj, src_array, band_count)
        return dst_obj

    def _crop_aligned_tiled(
        self,
        mask: RasterBase,
        mask_noval: int | float | None,
        dst_obj: Any,
        band_count: int,
        fills: list,
    ) -> None:
        """Stamp the mask's no-data layout onto the source one window at a time.

        Reads the source (all bands) and the mask band a square tile at a time,
        applies the source no-data value where the mask is no-data, and writes
        each masked block straight into `dst_obj`, so the full arrays are never
        held together. The operation is purely per-pixel, hence byte-identical
        to the whole-array path (#969).

        Args:
            mask: The already-aligned raster mask supplying the no-data layout.
            mask_noval: The mask's no-data value used to locate masked cells.
            dst_obj: The destination Dataset the masked blocks are written into.
            band_count: Number of bands in the source raster.
            fills: Per-band value to write into masked cells, resolved once by
                the caller so it is neither re-derived nor re-checked per tile.
        """
        for xoff, yoff, xsize, ysize in self._ds.io._tile_offsets():
            window = [xoff, yoff, xsize, ysize]
            # read_array() is called with no chunks=, so it always returns a
            # plain ndarray here (the dask.Array arm of ArrayLike is unreachable).
            mask_tile = cast(
                np.typing.NDArray,
                cast("Dataset", mask)._read_array(band=0, window=window, unpack=False),
            )
            src_tile = cast(
                np.typing.NDArray,
                # `squeeze=True` keeps the classic `(bands, rows, cols)` for this band-wise
                # tile write, not the dimension-preserving default (#1241).
                self._ds.io.read_array(window=window, unpack=False, squeeze=True),
            )
            mask_no_data = is_no_data(mask_tile, mask_noval)
            self._apply_mask_nodata(src_tile, mask_no_data, band_count, fills)
            if band_count > 1:
                for band in range(band_count):
                    dst_obj.raster.GetRasterBand(band + 1).WriteArray(
                        src_tile[band, :, :], xoff, yoff
                    )
            else:
                dst_obj.raster.GetRasterBand(1).WriteArray(src_tile, xoff, yoff)

    def _check_alignment(self, mask) -> bool:
        """Check if raster is aligned with a given mask raster."""
        if not isinstance(mask, RasterBase):
            raise TypeError("The second parameter should be a Dataset")

        return self._ds.rows == mask.rows and self._ds.columns == mask.columns

    def same_grid(self, other: Dataset, *, compare_crs: bool = True) -> bool:
        """Whether ``other`` occupies this dataset's pixel grid, in the same CRS.

        Size alone is not the question: this also requires the same CRS and the
        same geotransform, so two rasters that pass it can be combined cell by
        cell without resampling — which is exactly what
        :meth:`Analysis.combine <pyramids.dataset.engines.Analysis.combine>`
        asks before it does so.

        Geotransform components are compared with a small relative tolerance so
        that byte-for-byte-identical grids (the normal case for per-band files
        of one scene) compare equal even after the round-trip through GDAL's
        floating-point geotransform.

        Args:
            other (Dataset):
                Dataset to compare against this one.
            compare_crs (bool):
                Whether the CRSes must agree too. Default `True`. Pass `False`
                for the one case where a missing CRS is not a mismatch: an input
                that carries no CRS tag at all still sits on this raster's cells
                when its geotransform and size match, and inherits this one's
                georeferencing downstream. `pyramids raster calc` uses it for exactly
                that.

        Returns:
            bool:
                `True` iff both rasters occupy the same pixel grid — in the same
                CRS unless `compare_crs=False`.

        Raises:
            TypeError:
                `other` is not a Dataset. Reported here rather than as an
                `AttributeError` from the first geo-property read.

        Examples:
            - Two rasters built on one grid can be combined cell by cell:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> geo_ref = GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326)
              >>> a = Dataset.from_array(np.zeros((20, 20), "float32"), geo_ref=geo_ref)
              >>> b = Dataset.from_array(np.ones((20, 20), "float32"), geo_ref=geo_ref)
              >>> a.spatial.same_grid(b)
              True

              ```

            - A different origin is a different grid, even at the same size and
              CRS — `align` brings it onto this one:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> here = Dataset.from_array(
              ...     np.zeros((8, 8), "float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326),
              ... )
              >>> coarse = Dataset.from_array(
              ...     np.zeros((4, 4), "float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.5, epsg=4326),
              ... )
              >>> here.spatial.same_grid(coarse)
              False
              >>> here.spatial.same_grid(coarse.spatial.align(here))
              True

              ```

            - Identical numbers in a different CRS describe a different grid:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> lonlat = Dataset.from_array(
              ...     np.zeros((4, 4), "float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=4326),
              ... )
              >>> projected = Dataset.from_array(
              ...     np.zeros((4, 4), "float32"),
              ...     geo_ref=GeoReference(top_left_corner=(0.0, 5.0), cell_size=0.25, epsg=3857),
              ... )
              >>> lonlat.spatial.same_grid(projected)
              False

              ```

        See Also:
            Spatial.align: Resamples a mismatched raster onto this one's grid,
                so that `same_grid` then holds.
            Analysis.combine: Combines two rasters cell by cell, and raises
                unless this predicate holds.
        """
        if not isinstance(other, RasterBase):
            raise TypeError(f"`other` must be a Dataset, got {type(other).__name__}")
        ds = self._ds
        return (
            # `crs_equal(crs_spec(...))`, not `a.epsg == b.epsg`: `epsg` is None
            # for any CRS without an EPSG authority, so two *different* such
            # CRSes both reported None and compared equal. Two geostationary
            # rasters at different sub-satellite longitudes were read as one
            # grid, and the band stack silently dropped every band after the
            # first.
            (
                not compare_crs
                or crs_equal(crs_spec(ds.epsg, ds.crs), crs_spec(other.epsg, other.crs))
            )
            and ds.rows == other.rows
            and ds.columns == other.columns
            and bool(
                np.allclose(
                    np.asarray(ds.geotransform),
                    np.asarray(other.geotransform),
                    rtol=1e-7,
                )
            )
        )

    def align(
        self,
        alignment_src: Dataset,
        *,
        method: str = DEFAULT_RESAMPLING,
    ) -> Dataset:
        """Align the current dataset (rows and columns) to match a given dataset.

        Copies spatial properties from alignment_src to the current raster:
            - The coordinate system
            - The number of rows and columns
            - Cell size
        Then resamples values from the current dataset onto that grid using `method` (nearest neighbor by
        default, so the historical behaviour is unchanged).

        Args:
            alignment_src (Dataset):
                Spatial information source raster to get the spatial information (coordinate system, number of rows and
                columns). The data values of the current dataset are resampled to this alignment.
            method (str, keyword-only):
                Resampling method, case-insensitive. Default is "nearest neighbor". Accepts the same algorithm
                names as :meth:`Spatial.to_crs`: "nearest" (alias "nearest neighbor"), "bilinear", "cubic",
                "cubic_spline", "lanczos", "average", "mode", "max", "min", "med", "q1", "q3", "sum", and "rms"
                (the GDAL warp algorithms; "sum"/"rms" need GDAL >= 3.1/3.3). The aggregating algorithms
                ("min", "max", "average", "mode", "med", "q1", "q3", "sum", "rms") honour the source no-data
                value when the raster declares one: no-data cells are excluded from the kernel and a kernel that
                is entirely no-data yields no-data. A raster that carries no no-data marker has nothing to
                exclude, so every cell — including a sentinel fill such as 9999 — is treated as valid data.

        Returns:
            Dataset: A new aligned Dataset.

        Note:
            - **The cells of the template that the raster does not reach are no-data.** They hold the no-data
              value of the raster. A raster that declares none gets a value that its data does not use, or a
              mask when it has none to spare, as in :meth:`Spatial.to_crs`. The result declares that value.
            - **`method` is keyword-only.** Pass it by name (`align(template, method="bilinear")`), matching
              :meth:`DatasetCollection.align`. This deliberately differs from :meth:`Spatial.to_crs` /
              :meth:`Spatial.resample`, which accept `method` positionally — a bare positional resampling name
              after a `Dataset` template reads poorly and would collide with the collection API's `inplace` slot.
            - **Output dtype follows the template, not the source.** The aligned raster is built with
              `alignment_src`'s data type, so resampling a floating-point source onto an integer-typed template
              with an interpolating `method` ("bilinear"/"cubic"/...) silently drops the fractional part (the
              interpolated values are cast to the template's integer type). Match the template dtype to the
              source, or use "nearest", to avoid it.
            - **CF packing follows the source.** The warp moves the source's stored values, so the source's
              `scale_factor` / `add_offset` are carried onto the result, which reads back in the source's physical
              units; the template's own packing, if any, plays no part.
            - **Cross-CRS aligns resample twice.** When the source and `alignment_src` CRSes differ, the data is
              first reprojected onto an intermediate grid and then resampled onto the template grid, so a
              non-nearest `method` is applied twice. For interpolating kernels ("bilinear"/"cubic") that means the
              result is a little more smoothed than a same-CRS align with the identical `method`; for aggregating
              kernels it changes the statistic itself — "sum" double-aggregates and inflates the total, and
              "average"/"mode"/... become differently weighted, not smoother. The output grid is always exact;
              only pixel values differ. Reproject the source to the template CRS first when an aggregating `method`
              must be exact (a single-pass warp).

        Examples:
            - The source dataset has a `top_left_corner` at (0, 0) with a 5*5 alignment, and a 0.05 degree cell size.

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.rand(5, 5)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> (dataset.rows, dataset.columns, dataset.epsg, dataset.band_count)
              (5, 5, 4326, 1)

              ```

            - The dataset to be aligned has a top_left_corner at (-0.1, 0.1) (i.e., it has two more rows on top of the
              dataset, and two columns on the left of the dataset).

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> arr_target = np.random.rand(10, 10)
              >>> dataset_target = Dataset.from_array(
              ...     arr_target,
              ...     geo_ref=GeoReference(top_left_corner=(-0.1, 0.1), cell_size=0.07, epsg=4326),
              ... )
              >>> (dataset_target.rows, dataset_target.columns, dataset_target.geotransform[1])
              (10, 10, 0.07)

              ```

            ![align-source-target](./../../_images/dataset/align-source-target.png)

            - Now call the `align` method and use the source dataset as the alignment template. The aligned
              dataset adopts the source's cell size, dimensions, and CRS:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> source = Dataset.from_array(
              ...     np.random.rand(5, 5),
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> target = Dataset.from_array(
              ...     np.random.rand(10, 10),
              ...     geo_ref=GeoReference(top_left_corner=(-0.1, 0.1), cell_size=0.07, epsg=4326),
              ... )
              >>> aligned = target.spatial.align(source)
              >>> (aligned.rows, aligned.columns, aligned.geotransform[1], aligned.epsg)
              (5, 5, 0.05, 4326)

              ```

            ![align-result](./../../_images/dataset/align-result.png)

            - Choose a different resampling method (e.g. bilinear) while still landing on the template's exact
              grid. The default stays nearest neighbor, so only callers that opt in change behaviour:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> source = Dataset.from_array(
              ...     np.arange(25, dtype=np.float32).reshape(5, 5),
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> template = Dataset.from_array(
              ...     np.zeros((10, 10), dtype=np.float32),
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.025, epsg=4326),
              ... )
              >>> aligned = source.spatial.align(template, method="bilinear")
              >>> (aligned.rows, aligned.columns, aligned.epsg)
              (10, 10, 4326)

              ```

        Raises:
            TypeError: `alignment_src` is not a `RasterBase`, or `method` is not a string.
            ValueError: `method` is not one of the supported interpolation methods, or either
                raster is a root NetCDF container, which has no bands of its own.
            CRSError: Either raster has no CRS. Aligning needs both, and
                pyramids will not assume WGS 84 for an unprojected grid
                (ARC-26).
        """
        if isinstance(alignment_src, RasterBase):
            src = alignment_src
        else:
            raise TypeError(
                "First parameter should be a Dataset, as Dataset.read_file returns, "
                f"given {type(alignment_src)}"
            )
        for raster in (self._ds, src):
            if getattr(raster, "_is_root_container", False):
                raise ValueError(
                    "spatial.align() works on a single variable, not a root NetCDF container -- "
                    "call get_variable(<name>) first, or call align() on the container itself, "
                    "which fans out per variable and takes a container to align onto."
                )

        # Validate/resolve the method up front so a bad name is rejected before any warp runs, even on the
        # same-CRS path (where `to_crs` below is skipped and would otherwise be the only validator).
        resample_alg: int = resolve_resampling(method)

        # reproject the raster to match the projection of alignment_src
        # Both sides are required, and the check must sit OUTSIDE the inequality
        # below: two CRS-less rasters both report `epsg is None`, so they compare
        # equal, skip the branch, and the result is still stamped with the
        # reference's projection further down (ARC-26).
        own_crs = require_crs_spec(
            self._ds.epsg, self._ds.crs, "align a raster onto another grid"
        )
        target_crs = require_crs_spec(
            src.epsg, src.crs, "align onto this reference grid"
        )
        reprojected_raster_b: Dataset = self._ds
        # Compare the resolved CRS, not `epsg` alone: two grids with different
        # real CRSes can both report `epsg is None` (the geostationary shape),
        # compare equal, skip the warp, and be stamped with the reference's
        # projection further down (ARC-26). `crs_equal` rather than `!=`, because
        # `crs_spec` falls back to the raw WKT for a CRS with no EPSG authority
        # -- exactly that case -- so two spellings of one CRS would otherwise
        # warp the data through an identity transform.
        if not crs_equal(own_crs, target_crs):
            reprojected_raster_b = self.to_crs(target_crs, method=method)  # type: ignore[assignment]
        # The target grid can reach beyond the raster. Those cells get the value that marks
        # the empty cells of the raster, which a reprojection above has declared already.
        marks: Sequence[Any] = self._ds.no_data_value
        masked = False
        if not self._states_its_no_data():
            fills, masked = reprojected_raster_b.spatial._empty_cell_marks()
            marks = fills or reprojected_raster_b.no_data_value
            target_kind = np.dtype(src.numpy_dtype[0])
            if None not in marks and not all(
                fits_dtype(mark, target_kind) for mark in marks
            ):
                # The result has the type of the reference, which cannot hold this value.
                # One that the raster declares itself is cast to that type, as it always was.
                masked = True
        dst_obj = self._ds.__class__._build_dataset(
            src.columns,
            src.rows,
            self._ds.band_count,
            src.gdal_dtype[0],
            src.geotransform,
            src.crs,
            None if masked else marks,
        )
        carry_alpha(reprojected_raster_b.raster, dst_obj.raster)
        # resample the reprojected_RasterB onto the freshly built target grid using the requested algorithm
        gdal.ReprojectImage(
            reprojected_raster_b.raster,
            dst_obj.raster,
            src.crs,
            src.crs,
            resample_alg,
        )
        if masked:
            self._mask_the_empty_cells(
                reprojected_raster_b.raster,
                dst_obj.raster,
                src.crs,
                src.crs,
                resample_alg,
            )
        # ReprojectImage moves only pixels onto the freshly built grid, so the
        # output would otherwise lose the class legend, RAT, and band/dataset
        # metadata. Carry them over from the (possibly reprojected) source (#1029).
        carry_raster_metadata(reprojected_raster_b.raster, dst_obj.raster)
        # And the CF packing, which is not part of that metadata: the pixels moved
        # here are stored counts, so `align` has to say what turns them back into
        # measurements or a packed raster comes out a hundredfold off (#1124).
        carry_packing(reprojected_raster_b.raster, dst_obj.raster)

        return dst_obj

    def _crop_with_raster(
        self,
        mask: gdal.Dataset | str,
    ) -> Dataset:
        """Crop this raster using another raster as a mask.

        Args:
            mask (Dataset | str):
                The raster you want to use as a mask to crop this raster; it can be a path or a GDAL Dataset.

        Returns:
            Dataset:
                The cropped raster.
        """
        # get information from the mask raster
        if isinstance(mask, (str, Path)):
            mask = self._ds.__class__.read_file(mask)
        elif not isinstance(mask, RasterBase):
            raise TypeError(
                "The second parameter has to be either path to the mask raster or a gdal.Dataset object"
            )
        if not self._check_alignment(mask):
            # first align the mask with the src raster
            mask = cast("Dataset", mask).spatial.align(self._ds)
        # crop the src raster with the aligned mask
        dst_obj = self._crop_aligned(self._with_declared_gaps(cast("Dataset", mask)))
        counted = counted_cells(self._ds.raster)
        if counted is not None and not self._states_its_no_data():
            # The cells were copied without the mask that hides some of them.
            for index, empty in enumerate(dst_obj.no_data_value):
                band = dst_obj.raster.GetRasterBand(index + 1)
                cells = band.ReadAsArray()
                band.WriteArray(np.where(counted, cells, empty).astype(cells.dtype))

        # Hand the trim the *base* Dataset, not the subclass. `_crop_aligned` builds its result as
        # `self._ds.__class__(...)`, so on a NetCDFBase receiver it is a NetCDFBase — and
        # Historically (#1073) this died with `TypeError: got an unexpected keyword
        # argument 'geo'`, because the NetCDFBase override took a different keyword set
        # from the base. #1075 converged the signatures, so that specific divergence
        # is gone -- but a subclass may still override a constructor, so intermediate
        # GDAL results are still built through the base class rather than `type(self)`.
        dst_obj = _Spatial._correct_wrap_cutline_error(
            _Spatial._as_base_dataset(dst_obj)
        )
        return dst_obj

    @staticmethod
    def _with_declared_gaps(mask: Dataset) -> Dataset:
        """A raster mask whose gaps a no-data value marks.

        :meth:`align` marks the cells that a raster does not reach by a mask when it has no
        value for them, and a crop looks for the gaps of its mask by value.

        Args:
            mask: The mask, on the grid of the raster that is cropped.

        Returns:
            Dataset: `mask`, or the cells of its own mask as a raster that declares `0` when
            it declares no value itself.
        """
        counted = counted_cells(mask.raster)
        if counted is not None and mask.no_data_value[0] is None:
            mask = mask.__class__._build_dataset(
                mask.columns,
                mask.rows,
                1,
                gdal.GDT_Byte,
                mask.geotransform,
                mask.crs,
                0,
                array=counted.astype("uint8"),
            )
        return mask

    @staticmethod
    def _base_dataset_class(source: type) -> type[Dataset]:
        """The plain `Dataset` class sitting directly above `RasterBase` in `source`'s MRO.

        Intermediate GDAL results must not be built through a subclass: a subclass may override the
        constructors shared raster code calls. `NetCDFBase.from_array` and the base now agree on a
        keyword-only `geo_ref` core (#1075), so that particular mismatch no longer bites; the
        guard remains because an override may still narrow behaviour — `NetCDFBase.from_array`
        returns a `NetCDF` and adds `variable_name` / `dims` / `encoding` / `attrs`.

        Args:
            source: The class to walk, normally `type(some_dataset)`.

        Returns:
            type[Dataset]: The base class, or `source` unchanged when the walk finds nothing. That
            leaves such a caller exactly where it was, which is safer than the bare `next()` this
            replaced — whose `StopIteration` would have aborted the crop outright. (`Dataset`
            itself is not usable as the default: `dataset.dataset` imports this module, so here the
            name exists for type checkers only.)
        """
        found = next(
            (c for c in source.__mro__ if RasterBase in getattr(c, "__bases__", ())),
            source,
        )
        return cast("type[Dataset]", found)

    @staticmethod
    def _as_base_dataset(src: RasterBase) -> Dataset:
        """Re-wrap `src` as the plain `Dataset` above `RasterBase`, preserving how it was opened.

        See :meth:`_base_dataset_class` for why the subclass must not carry into an intermediate.
        Returns `src` unchanged when it already is the base class, so the common path allocates
        nothing; otherwise the new wrapper is given the same access mode and GDAL environment, or
        it would silently come back read-only and without the source's open options.

        Args:
            src: The dataset to normalise.

        Returns:
            Dataset: `src` itself, or a base-class wrapper over the same GDAL dataset.
        """
        base_cls = _Spatial._base_dataset_class(src.__class__)
        if type(src) is base_cls:
            return cast("Dataset", src)
        carried = {
            name: getattr(src, name)
            for name in ("access", "gdal_env", "open_options")
            if getattr(src, name, None) is not None
        }
        return cast("Dataset", base_cls(src.raster, **carried))

    @staticmethod
    def _cutline_window_bounds(
        src: RasterBase, feature: FeatureCollection | GeoDataFrame
    ) -> Bbox | None:
        """The source-grid window that contains every cell the cutline can touch.

        Returns `(west, south, east, north)` snapped to source pixel edges and grown by
        one cell on each side so a "touch" crop keeps every cell the polygon merely
        grazes, then clipped to the source extent. `gdal.Warp` bounded to this window
        masks and trims to exactly the same cells the full-source warp would, because the
        cutline masks every cell outside the polygon regardless of the window — only the
        read shrinks.

        The window is only computed when the cutline is **already in the source CRS**. A
        reprojected cutline is not eligible: `geopandas` reprojects a polygon by moving
        its vertices, leaving straight edges, whereas GDAL densifies the cutline when it
        transforms it, so its masked region bulges past the vertex envelope on a curving
        projection — the window would under-cover it and the crop would come back
        truncated. A same-CRS cutline is applied by GDAL with no transform and so no
        densification, so its edges stay straight in source coordinates and the polygon's
        `total_bounds` envelope is exact — for any polygon, not only axis-aligned ones.

        The snapping itself is :class:`~pyramids.dataset.window.Window`'s: covering the
        envelope is `from_bounds`, the touch margin is `buffer(1)`, clipping to the source
        is `crop`, and the map-space window is `to_bounds`. Doing the same arithmetic by
        hand here is how the two drifted apart.

        Returns `None`, falling back to the full-source warp, whenever the optimisation
        cannot be applied safely: a rotated, sheared or non-north-up geotransform; a
        missing or differing CRS; a degenerate (non-finite or zero-width) envelope; or a
        cutline that does not overlap the source (left for the existing "no valid pixels"
        error). A zero-width envelope means a point, line or collapsed-polygon cutline,
        which GDAL rejects ("Cutline not of polygon type") on the full-source path too, so
        declining the optimisation costs nothing.

        Args:
            src: The raster being cropped.
            feature: The cutline.

        Returns:
            Bbox | None:
                The clipped window, or None to fall back.
        """
        window: Bbox | None = None
        geotransform = src.raster.GetGeoTransform()
        source_crs = src.crs
        north_up = GeoTransform(*geotransform).is_north_up
        same_crs = (
            bool(source_crs)
            and feature.crs is not None
            and crs_equal(source_crs, feature.crs.to_wkt())
        )
        if north_up and same_crs:
            envelope = tuple(float(v) for v in feature.total_bounds)
            min_x, min_y, max_x, max_y = envelope
            usable = (
                all(math.isfinite(v) for v in envelope)
                and min_x < max_x
                and min_y < max_y
            )
            if usable:
                clipped = (
                    Window.from_bounds(
                        cast("Bbox", envelope),
                        geotransform,
                    )
                    .buffer(1)
                    .crop(rows=src.rows, cols=src.columns)
                )
                if clipped is not None:
                    window = clipped.to_bounds(geotransform)
        return window

    @staticmethod
    def _whole_cells_bounds(src: RasterBase, feature: FeatureCollection) -> Bbox | None:
        """The bounds of the whole cells inside the bounding box of the cutline.

        They are what `touch=False` keeps. GDAL would find them itself with `cropToCutline`,
        but it takes the raster to be north-up. On a south-up one it leaves the rows alone, or
        changes the size of the cells, and a box that holds no whole cell gives it cells of
        zero or negative size.

        Args:
            src: The raster being cropped.
            feature: The cutline, in the CRS of `src`.

        Returns:
            Bbox | None:
                `(west, south, east, north)`, which can reach beyond the raster. `None` leaves
                the choice to GDAL: the grid is rotated, or the box has no area.

        Raises:
            ValueError: No whole cell lies inside the box.
        """
        bounds: Bbox | None = None
        west, south, east, north = (float(v) for v in feature.total_bounds)
        grid = GeoTransform(*src.raster.GetGeoTransform())
        has_area = math.isfinite(west + south + east + north) and west < east
        if grid.is_axis_aligned and has_area and south < north:
            edges = grid.invert(np.array([west, east]), np.array([south, north]))
            first = [math.ceil(float(edge.min()) - _WHOLE_CELL_SLACK) for edge in edges]
            last = [math.floor(float(edge.max()) + _WHOLE_CELL_SLACK) for edge in edges]
            if first[0] >= last[0] or first[1] >= last[1]:
                raise _NoWholeCellError(_NO_WHOLE_CELL)
            x, y = grid.apply(
                np.array([first[0], last[0]]), np.array([first[1], last[1]])
            )
            bounds = (float(x.min()), float(y.min()), float(x.max()), float(y.max()))
        return bounds

    @staticmethod
    def _cutline_segment_length(
        src: RasterBase, feature: FeatureCollection
    ) -> float | None:
        """Densification step for the cutline, about one source pixel wide.

        Dividing the cutline's envelope into a fixed number of parts is scale-free and
        therefore wrong in general: 64 segments across a 64 km window is a 1 km chord,
        fine against 1 km pixels, but 64 segments across a continental lon/lat bbox is
        a ~50 km chord whose sagitta swallows many cells of a 30 m grid. Since the
        reprojected envelope becomes `outputBounds`, that under-coverage truncates the
        crop.

        The step is therefore measured, not assumed: one source pixel is transformed
        into the cutline's own CRS, which converts between their units without either
        being named. The result is floored at 1/4096 of the envelope so a very fine
        raster under a very large window cannot explode the vertex count.

        Args:
            src: The raster being cropped.
            feature: The cutline, in its own CRS.

        Returns:
            float | None: The segment length in the cutline's units, or ``None`` when
            the envelope is degenerate or the scale cannot be measured — in which case
            the caller reprojects the outline undensified, as it did before.
        """
        minx, miny, maxx, maxy = (float(v) for v in feature.total_bounds)
        span = max(maxx - minx, maxy - miny)
        if not (math.isfinite(span) and span > 0):
            return None
        length: float | None = None
        try:
            x0, dx, _, y0, _, dy = src.raster.GetGeoTransform()
            pixel = min(abs(dx), abs(dy))
            to_cutline = Transformer.from_crs(
                crs_from_user_input(src.crs), feature.crs, always_xy=True
            )
            ax, ay = to_cutline.transform(x0, y0)
            bx, by = to_cutline.transform(x0 + pixel, y0)
            step = math.hypot(bx - ax, by - ay)
            if math.isfinite(step) and step > 0:
                length = max(step, span / 4096.0)
        except (RuntimeError, ValueError, TypeError, AttributeError):
            # Narrow rather than bare: these are what a missing geotransform, an
            # unparseable CRS or a transform PROJ refuses actually raise. Catching
            # everything would swallow genuine bugs in the measurement itself and
            # silently degrade the crop instead of failing.
            length = None
        return length

    @staticmethod
    def _cutline_in_source_crs(
        src: RasterBase, feature: FeatureCollection
    ) -> FeatureCollection:
        """Reproject a cutline into the raster's own CRS, densifying it first.

        A cutline in a different CRS used to be handed to GDAL as-is. That silently
        broke `touch=True` crops: :meth:`_cutline_window_bounds` refuses a differing
        CRS, so no `outputBounds` was set and `cropToCutline` is false under `touch`,
        leaving the whole source grid in place. The crop then depended entirely on
        :meth:`_correct_wrap_cutline_error` trimming an all-no-data border — and a
        raster that declares **no no-data value** has no border to detect, so
        `crop(bbox=..., epsg=<other CRS>)` returned the raster *uncropped*, with no
        error. Setting a no-data value on the same raster made the identical call crop
        correctly, which is what made the bug so easy to miss.

        Bringing the cutline into the source CRS here fixes it at the root: the window
        optimisation applies again and GDAL needs no cutline transform, so the crop is
        bounded by the cutline's own window rather than by an incidental no-data
        border. The two cases are not made identical — with a no-data value the
        subsequent trim still tightens the result by the touch margin and the
        reprojection slack, so a band that declares one crops a few cells closer —
        but neither case can any longer return the raster uncropped.

        The edges are densified before reprojecting. A straight edge in one CRS is
        generally a *curve* in another, so reprojecting only the four corners of a bbox
        would cut inside the requested area wherever the true edge bows outward — and
        because the reprojected envelope becomes `outputBounds`, an under-covered edge
        truncates the crop rather than merely blurring it. The segment length comes
        from :meth:`_cutline_segment_length`, which measures one source pixel in the
        cutline's own units, so the density follows the raster's resolution instead of
        a fixed division of the envelope.

        A cutline without a CRS is in the CRS of the raster, as a `bbox` without `epsg` is.
        GDAL would take its coordinates for longitude and latitude, because the cutline
        reaches it as GeoJSON. On a raster in metres that stopped at an "Invalid latitude",
        or looked for the cells in another place (#2177).

        Args:
            src: The raster being cropped.
            feature: The cutline, in any CRS or without one.

        Returns:
            FeatureCollection: The cutline in `src`'s CRS, or `feature` unchanged when
            `src` has no CRS or they already agree.
        """
        source_crs = src.crs
        if source_crs and feature.crs is None:
            feature = feature.set_crs(crs_from_user_input(source_crs))
        result = feature
        needs_reprojection = (
            bool(source_crs)
            and feature.crs is not None
            and not crs_equal(source_crs, feature.crs.to_wkt())
        )
        if needs_reprojection:
            densified = feature.copy()
            step = _Spatial._cutline_segment_length(src, feature)
            if step is not None:
                densified.geometry = densified.geometry.segmentize(step)
            result = densified.to_crs(crs_from_user_input(source_crs))
        return result

    def _crop_bbox_windowed(
        self,
        bbox: Bbox | list[float],
        crs: Any,
    ) -> Dataset | None:
        """Crop an axis-aligned bbox by reading only its pixel window.

        The default bbox crop wraps the box in a one-row cutline and runs
        `gdal.Warp`; over a huge or `/vsicurl` source that is far heavier than
        a plain windowed read (#957). When the crop needs neither reprojection nor
        antimeridian handling, this reads just the AOI window straight from the
        source and rebuilds the geotransform, so a small crop out of a very large
        remote raster never triggers a full read.

        Semantics: the crop keeps **every pixel the box overlaps** — the cells from
        `floor` of the west/north edges to `ceil` of the east/south edges in
        pixel space — the same all-touched convention :meth:`pyramids.dataset.engines.io._IO.read_array`
        uses for its `bbox=` argument. The `bbox=` crop's warp fallback
        (reprojection / rotated grids) is run with an all-touched cutline so it
        keeps the same cells; only a user-supplied polygon `mask=` keeps GDAL's
        centre-containment default. The windowed read is passed through the same
        :meth:`_correct_wrap_cutline_error` trim, so an all-no-data crop raises the
        same "no valid pixels" error and an all-no-data border is cut off the
        same way.

        Eligibility (returns `None` to fall back to the warp path otherwise):

        - the source is north-up (no rotation/shear, `dx > 0`, `dy < 0`);
        - the bbox CRS equals the source CRS, so no reprojection is needed;
        - the box is a normal `west < east`, `south < north` quadruple that
          overlaps the source (a transposed or non-overlapping box is left to the
          warp path, which reports it with a clear error).

        Args:
            bbox (Bbox | list[float]):
                `(west, south, east, north)` in the CRS named by `crs`.
            crs (Any):
                CRS of `bbox` — anything :func:`crs_equal` accepts (EPSG code,
                WKT/authority string).

        Returns:
            Dataset | None:
                The windowed crop, or `None` when the fast path does not apply.
        """
        result: Dataset | None = None
        geotransform = self._ds.raster.GetGeoTransform()
        x0, dx, _, y0, _, dy = geotransform
        north_up = GeoTransform(*geotransform).is_north_up
        source_crs = self._ds.crs
        west, south, east, north = (float(v) for v in bbox)
        eligible = (
            north_up
            and bool(source_crs)
            and crs_equal(source_crs, crs)
            and west < east
            and south < north
        )
        if eligible:
            columns, rows = self._ds.columns, self._ds.rows
            # Cells whose extent intersects the box (overlap / all-touched), snapped
            # outward to whole pixels, then clipped to the source grid. A tiny epsilon
            # (in pixel units) absorbs binary-float noise so an edge that is
            # mathematically on a pixel boundary does not flip floor/ceil by one pixel;
            # it is applied in the snap direction (floor edges up, ceil edges down) so
            # it drops nothing but noise-scale overlaps.
            eps = _GRID_SNAP_TOLERANCE
            xoff = min(max(math.floor((west - x0) / dx + eps), 0), columns)
            x_far = min(max(math.ceil((east - x0) / dx - eps), 0), columns)
            yoff = min(max(math.floor((y0 - north) / -dy + eps), 0), rows)
            y_far = min(max(math.ceil((y0 - south) / -dy - eps), 0), rows)
            x_size, y_size = x_far - xoff, y_far - yoff
            if x_size > 0 and y_size > 0:
                window = Window(xoff, yoff, x_size, y_size)
                # `unpack=False`: this is a window onto the store, not a computation
                # over it, so it moves counts and carries the recipe with them below.
                # `squeeze=True` keeps the classic `(bands, rows, cols)` the windowed crop
                # rebuild expects, not the dimension-preserving default (#1241).
                array = self._ds.io.read_array(
                    window=list(window.to_read_args()), unpack=False, squeeze=True
                )
                # `Window.transform` rather than the same arithmetic inline. On
                # the north-up grid this branch is gated to, the two agree
                # exactly; what the shared one adds is carrying the rotation
                # terms through instead of writing zeros, so it stays correct
                # by construction rather than by the gate above.
                new_gt = window.transform(self._ds.raster.GetGeoTransform())
                counted = counted_cells(self._ds.raster, window)
                undeclared = set(self._ds.no_data_value) == {None}
                # Rebuild on the base Dataset class (never a subclass like NetCDFBase), whose
                # from_array has the plain array->raster behaviour this path needs.
                base_cls = _Spatial._base_dataset_class(self._ds.__class__)
                dst = cast(
                    "Dataset",
                    base_cls.from_array(
                        array,
                        no_data_value=(
                            None
                            if counted is not None and undeclared
                            else self._ds.no_data_value
                        ),
                        geo_ref=GeoReference(geo=new_gt),
                    ),
                )
                if counted is not None:
                    give_mask(dst.raster, counted)
                carry_alpha(self._ds.raster, dst.raster)
                # Preserve the source CRS from its WKT so _correct_wrap_cutline_error
                # carries it onto the trimmed result (a custom CRS with no EPSG survives).
                dst.crs = source_crs
                carry_packing(self._ds.raster, dst.raster)
                # Same trim the warp path applies with touch=True: cut the all-no-data
                # border off and raise "no valid pixels" when the whole window is
                # no-data. The read above covered only the AOI, so this stays off the
                # full source.
                result = _Spatial._correct_wrap_cutline_error(dst)
        return result

    def _crop_with_polygon_warp(
        self,
        feature: FeatureCollection | GeoDataFrame,
        touch: bool = True,
        cutline_all_touched: bool = False,
        for_rows: bool = False,
    ) -> Dataset:
        """Crop raster with polygon.

            - Do not convert the polygon into a raster but rather use it directly to crop the raster using the
            gdal.warp function.

        Args:
            feature (FeatureCollection | GeoDataFrame):
                Vector mask.
            touch (bool):
                `False` cuts the result to the cells that lie wholly in the bounding box of the polygon.
                Defaults to True.
            cutline_all_touched (bool):
                Rasterize the cutline with `CUTLINE_ALL_TOUCHED=TRUE`, keeping every cell the cutline overlaps
                rather than only cells whose centre it contains. Set by the `bbox=` crop so its reprojection /
                rotated-grid fallback matches the windowed fast path's overlap semantics, and by
                `all_touched=True`. Defaults to False, GDAL's own rule. Ignored when `touch` is False.
            for_rows (bool):
                Crop for a table, which drops the gaps itself, so the result is not trimmed. When a band declares
                no no-data value, all bands become `float64`
                with `NaN` outside. When the polygon holds no centre the result is all gaps, where the crop otherwise
                raises. Needs `touch=True`.

        Returns:
            Dataset:
                Cropped dataset.

        Raises:
            TypeError: `feature` is not a vector.
            ValueError: No cell that the polygon keeps holds data, or no whole cell fits in its bounding box. It
                says so when the polygon has no CRS and was read in that of the raster.
        """
        if isinstance(feature, GeoDataFrame):
            feature = FeatureCollection(feature)
        else:
            if not isinstance(feature, FeatureCollection):
                raise TypeError(
                    f"The function takes only a FeatureCollection or GeoDataFrame, given {type(feature)}"
                )

        undeclared = self._undeclared_crs()
        if undeclared:
            # GDAL reads the CRS off the raster, and so do the helpers below. A view that
            # declares it stands in for the raster of a NetCDF variable that does not.
            view = gdal.Translate(
                "", self._ds.raster, format="VRT", outputSRS=undeclared
            )
            stand_in = _Spatial._base_dataset_class(self._ds.__class__)(view)
            return stand_in.spatial._crop_with_polygon_warp(
                feature, touch, cutline_all_touched, for_rows
            )

        assumed = feature.crs is None and bool(self._ds.crs)
        feature = self._cutline_in_source_crs(self._ds, feature)
        try:
            cropped = self._cut_along(feature, touch, cutline_all_touched, for_rows)
        except ValueError as error:
            if not assumed:
                raise
            # In degrees, say: such a mask worked on a raster in metres by GDAL's guess.
            raise type(error)(f"{error} {_MASK_CRS_ASSUMED}") from error
        return cropped

    def _cut_along(
        self,
        feature: FeatureCollection,
        touch: bool,
        cutline_all_touched: bool,
        for_rows: bool,
    ) -> Dataset:
        """Warp the raster along a cutline that is in its own CRS.

        Args:
            feature: The cutline, as :meth:`_cutline_in_source_crs` gives it.
            touch: See :meth:`_crop_with_polygon_warp`, as for the other two.
            cutline_all_touched: Whether the polygon keeps the cells that it only touches.
            for_rows: Whether the crop is made for a table.

        Returns:
            Dataset: Cropped dataset.

        Raises:
            ValueError: No cell that the polygon keeps holds data, or no whole cell fits in its bounding box.
        """
        # gdal.Warp's cutlineDSName needs a *path*; stage the vector in
        # /vsimem/ through the internal OGR bridge. The path is unlinked
        # automatically when the with-block exits.
        # Intermediate GDAL warp results are built on the base Dataset class, never a subclass:
        # `_correct_wrap_cutline_error` calls `from_array`, whose NetCDFBase override takes a
        # different signature. See `_base_dataset_class`.
        base_cls = _Spatial._base_dataset_class(self._ds.__class__)

        # The warp output (VRT) may resolve the cutline lazily, so we must
        # complete every access that could touch the cutline path inside
        # the with-block that keeps that path alive.
        # With touch=True the warp keeps the whole source grid (cropToCutline is
        # False) and _correct_wrap_cutline_error reads it back to trim the no-data
        # border, so peak memory tracked the *source*, not the crop (#854). Bound the
        # warp to the cutline's own window first: the trimmed result is identical
        # because every non-no-data cell lives inside that window, but the read shrinks
        # from the source to the crop. With touch=False the window is the crop itself.
        find_window = self._cutline_window_bounds if touch else self._whole_cells_bounds
        window = find_window(self._ds, feature)
        fills, kind, masked = self._marks_outside(for_rows, window)
        # Pin the resolution to the source's own so the windowed warp is a pixel-exact
        # subset and cannot resample; only needed when a window is set.
        gt = self._ds.raster.GetGeoTransform() if window else None
        with _feature_ogr.as_vsimem_path(feature) as cutline_path:
            cut: dict[str, Any] = {
                "cropToCutline": not touch and window is None,
                "cutlineDSName": cutline_path,
                # State the cutline's CRS rather than letting GDAL read it back from
                # the staged file. The cutline is staged as GeoJSON, which can name a
                # CRS only as an OGC URN, so a CRS with no authority code -- an
                # orthographic or Robinson grid, or one rescued from GDAL's PROJ
                # database -- is written with no CRS at all. GDAL then assumes the
                # GeoJSON default of CRS84 and transforms metre coordinates as
                # lon/lat, failing with "Invalid latitude" (issue #964).
                "cutlineSRS": None if feature.crs is None else feature.crs.to_wkt(),
                "multithread": True,
                "outputBounds": window,
                "xRes": abs(gt[1]) if gt else None,
                "yRes": abs(gt[5]) if gt else None,
                "warpOptions": (
                    ["CUTLINE_ALL_TOUCHED=TRUE"]
                    if touch and cutline_all_touched
                    else None
                ),
            }
            warp_options = gdal.WarpOptions(
                format="VRT",
                dstNodata=self._warp_nodata(fills),
                outputType=kind,
                dstAlpha=masked,
                **cut,
            )
            # `_base_dataset_class` already returns a `type[Dataset]`; the cast is for the
            # checker's benefit only.
            # Routed through warp_to_dataset for the pin: with `touch` false the
            # result is the raw VRT, which reads through to the source on every
            # access and previously held nothing alive.
            dst_obj = cast(
                "Dataset",
                warp_to_dataset(
                    self._ds,
                    warp_options,
                    dataset_class=cast("type[Dataset]", base_cls),
                    error_message="GDAL could not crop the dataset with the cutline.",
                    alpha_is_mask=masked,
                ),
            )
            if fills is not None:
                # Declared here rather than read back off the warp. GDAL does
                # stamp `-dstnodata` on the output's bands for most widths, but
                # an `Int64` / `UInt64` VRT reports no no-data at all through
                # either accessor even with `<NoDataValue>` in its XML -- so
                # those two came back declaring nothing, and the trim below,
                # which finds the rows and columns lying entirely outside the
                # cutline by reading the sentinel back, left the border in
                # place. Setting it from what we asked for makes every width
                # answer the same way.
                self._declare_fills(dst_obj, fills)
            counted = counted_cells(self._ds.raster)
            if counted is not None and (masked or fills is not None):
                dst_obj = self._without_hidden_cells(dst_obj, counted, fills, cut)
            return _Spatial._settled_crop(dst_obj, touch, cutline_all_touched, for_rows)

    def _without_hidden_cells(
        self,
        crop: Dataset,
        counted: np.ndarray,
        fills: list | None,
        cut: dict[str, Any],
    ) -> Dataset:
        """A crop in which the cells that the mask of the raster hides are empty.

        GDAL forgets the mask of a raster where the edge of a polygon crosses it, and the
        cells behind the mask come out as data. The mask is cut along the same polygon, so it
        lies on the grid of the crop.

        Args:
            crop: What the warp gave.
            counted: `True` for the cells of the raster that hold data.
            fills: The value of the empty cells in each band, or `None` when a mask marks them.
            cut: The options of the warp that decide which cells it gives.

        Returns:
            Dataset: A copy of `crop` in memory.
        """
        marks = gdal.GetDriverByName("MEM").Create(
            "", self._ds.columns, self._ds.rows, 1, gdal.GDT_Byte
        )
        marks.SetGeoTransform(self._ds.raster.GetGeoTransform())
        marks.SetProjection(self._ds.raster.GetProjection())
        marks.GetRasterBand(1).WriteArray(counted.astype("uint8"))
        # No `dstNodata`: GDAL starts with `0`, and would make each `0` of `marks` a `1`.
        options = gdal.WarpOptions(format="MEM", **cut)
        kept = gdal.Warp("", marks, options=options).ReadAsArray() != 0
        crop = crop.copy()
        for index in range(crop.band_count):
            band = crop.raster.GetRasterBand(index + 1)
            cells = band.ReadAsArray()
            empty = 0 if fills is None else fills[index]
            band.WriteArray(np.where(kept, cells, empty).astype(cells.dtype))
        if fills is None:
            give_mask(crop.raster, kept)
        else:
            self._declare_fills(crop, fills)
        return crop

    def _marks_outside(
        self, for_rows: bool, window: Bbox | None
    ) -> tuple[list | None, int, bool]:
        """What the warp writes into the cells outside a polygon.

        The cells outside the cutline have to hold something, and GDAL's default is `0`,
        which looks like a real observation and is declared nowhere. A band whose own
        sentinel is storable keeps it. One that declares none, or one that it cannot store,
        gets a value that the cells of the crop do not use, the same as the raster-mask
        crop, so `crop` answers the same way whichever mask it is given. A mask marks the
        cells when a band has no such value.

        Args:
            for_rows: See :meth:`_crop_with_polygon_warp`.
            window: The bounds that the warp reads, or `None` for the whole raster.

        Returns:
            tuple[list | None, int, bool]: A value for each band, or `None` to leave the
            warp unchanged; the GDAL type that the bands need to hold it; and whether a
            mask marks the cells instead.
        """
        kind, masked = gdal.GDT_Unknown, False
        fills: list | None
        if for_rows and None in self._ds.no_data_value:
            fills, kind = [np.nan] * self._ds.band_count, gdal.GDT_Float64
        elif for_rows:
            fills = self._empty_cell_fills(window)
        else:
            fills, masked = self._empty_cell_marks(window)
        return fills, kind, masked

    @staticmethod
    def _settled_crop(
        crop: Dataset, touch: bool, cutline_all_touched: bool, for_rows: bool
    ) -> Dataset:
        """Trim the result of a polygon warp, or refuse it when it holds nothing.

        Args:
            crop: What the warp gave.
            touch: See :meth:`_crop_with_polygon_warp`, as for the other two.
            cutline_all_touched: Whether the polygon keeps the cells that it only touches.
            for_rows: Whether the crop is made for a table.

        Returns:
            Dataset: `crop`, trimmed when `touch` is given and it is not for a table.

        Raises:
            ValueError: No cell holds data, or no whole cell fits in the box.
        """
        if for_rows:
            cells = crop._read_array(unpack=False, squeeze=True)
            empty = _Spatial._gaps_in(cells, crop.no_data_value).all()
            if empty and cutline_all_touched:
                raise ValueError(_NO_DATA_KEPT)
        elif touch:
            crop = _Spatial._correct_wrap_cutline_error(crop)
        elif not GeoTransform(*crop.geotransform).is_north_up:
            # GDAL chose the cells of a rotated grid, and does not check that one fits.
            raise _NoWholeCellError(_NO_WHOLE_CELL)
        return crop

    @staticmethod
    def _gaps_in(
        array: np.typing.NDArray, declared: Sequence[Any]
    ) -> np.typing.NDArray:
        """Which stored cells of a raster hold the no-data value of their band.

        Args:
            array: The stored cells, 2D for one band and 3D for several.
            declared: The no-data value of each band.

        Returns:
            np.ndarray: A boolean array of the shape of `array`.
        """
        # Not `==`: a NaN sentinel never equals itself, so `==` marks nothing
        # and the all-no-data frame GDAL leaves after a cutline warp survives
        # -- an oversized crop carrying a no-data border.
        #
        # `is_stored_no_data`, not `is_no_data`: this decides which rows and
        # columns get *deleted*, which is exactly the "decides what a reader
        # draws, counts or writes" case that predicate is documented for.
        # `is_no_data`'s operational `rtol` of 0.001 deleted everything within
        # a part per thousand of the sentinel -- and interior rows, not only
        # the border -- so a `float32` band of `-9995` cropped against a
        # `-9999` fill came back as a single cell. The sentinel is proved free
        # of the band's values at storage tolerance, so that is the tolerance
        # the consumer has to ask with, or it deletes data the search
        # deliberately preserved.
        if array.ndim == 3:
            # Per band, with each band's own sentinel. Asking band 0's of all
            # of them was harmless while every band declared the same value,
            # and stopped being so once a fill is derived per band: a raster
            # whose second band declares `0` while its first declares `-9999`
            # had its whole border judged against `-9999`, matched nothing in
            # band 2, and was never trimmed at all.
            gaps = np.stack(
                [
                    is_stored_no_data(band_values, declared[index])
                    for index, band_values in enumerate(array)
                ]
            )
        else:
            gaps = is_stored_no_data(array, declared[0])
        return np.asarray(gaps)

    @staticmethod
    def _correct_wrap_cutline_error(src: Dataset) -> Dataset:
        """Trim the all-nodata border GDAL leaves after a cutline warp.

        `gdal.Warp` with `cropToCutline=False` (the `touch=True`
        crop path) keeps the source grid and fills the cells outside the
        cutline with the no-data value, producing a frame of fully-nodata
        rows and columns around the real data. This rebuilds the dataset
        from the array with that border removed and the geotransform
        shifted to the new top-left corner. An all-nodata row or column
        between two parts of the data stays, so every cell keeps its place
        (#2173). A crop that is made for a table is not trimmed.

        A source whose bands have a mask of their own has its gaps there: a
        crop of a raster that has no value to spare for them. The masked cells
        count as gaps, and the result keeps the mask.

        The output CRS is copied from the source **WKT** (`src.crs`)
        rather than round-tripped through `src.epsg`: a custom CRS with
        no resolvable EPSG (e.g. a spherical-earth GRIB GEOGCS) would
        otherwise be relabelled — or, before issue #403 was fixed, crash
        on `sr_from_epsg` — so the exact source CRS is preserved. A source
        without a CRS gives a result without one (#2156).

        Args:
            src (Dataset): Result of the cutline warp, expected to carry a
                fully-nodata border. The no-data value of each band marks
                its gaps, and a row or column of the border goes when it
                is a gap in every band. The backing array must be 2D
                (single band) or 3D (band, row, col).

        Returns:
            Dataset: A new in-memory dataset without the all-nodata
            border, with the geotransform shifted to the trimmed
            top-left corner, and the no-data value, the mask and the band
            count preserved.
            The CRS is that of the source, and there is none when the source has none.

        Raises:
            ValueError: If the source array is neither 2D nor 3D, or holds
                nothing but gaps.

        See Also:
            Spatial.crop: Caller that applies this correction when
                `touch=True`.

        References:
            https://github.com/serapeum-org/pyramids-core/issues/74
        """
        # `unpack=False`: the trim cuts whole rows and columns off and writes the rest
        # back untouched, so it moves stored counts -- and the sentinel it matches them
        # against is a stored value too, which a physical read would never equal.
        # `carry_packing` hands the recipe to the rebuilt raster below.
        # `squeeze=True` keeps the classic `(bands, rows, cols)` (or 2-D) this trim rebuild
        # expects — it raises on a 4-D+ array — not the dimension-preserving default (#1241).
        big_array = src._read_array(unpack=False, squeeze=True)
        declared = src.no_data_value
        no_data_mask = _Spatial._gaps_in(big_array, declared)
        if big_array.ndim not in (2, 3):
            raise ValueError("Array must be 2D or 3D")
        counts = counted_cells(src.raster)
        if counts is not None:
            # A band without a value to spare has its empty cells in a mask.
            no_data_mask = no_data_mask | ~counts
        # A row or column is empty when it is a gap in every band.
        bands = (0,) if big_array.ndim == 3 else ()
        valid_rows = np.nonzero(~np.all(no_data_mask, axis=(*bands, -1)))[0]
        valid_cols = np.nonzero(~np.all(no_data_mask, axis=(*bands, -2)))[0]
        if valid_rows.size == 0 or valid_cols.size == 0:
            raise ValueError(_NO_DATA_KEPT)
        x_ind = valid_rows[0]
        y_ind = valid_cols[0]
        # Only the border goes. An empty row or column between two parts of the data
        # stays, or the cells behind it get the coordinates of other cells.
        small_array = big_array[
            ..., x_ind : valid_rows[-1] + 1, y_ind : valid_cols[-1] + 1
        ]
        # Use the source's separate X/Y pixel sizes (gt[1], gt[5]) rather than a single cell_size, so
        # a non-square grid (e.g. 2° lon, 1° lat) keeps its true latitude spacing. Identical to the
        # old cell_size form on square grids (gt[1] == -gt[5] == cell_size).
        warp_gt = src.raster.GetGeoTransform()
        x_cell, y_cell = warp_gt[1], warp_gt[5]
        new_x = src.x[y_ind] - x_cell / 2
        new_y = src.y[x_ind] - y_cell / 2
        new_gt = (new_x, x_cell, 0, new_y, 0, y_cell)
        new_src = src.from_array(
            small_array,
            # `None` for bands whose gaps are in a mask: a tuple of `None` would have
            # `from_array` declare `NaN`, also on whole numbers.
            no_data_value=(
                None if counts is not None and set(declared) == {None} else declared
            ),
            geo_ref=GeoReference(geo=new_gt, epsg=None),
        )
        if counts is not None:
            kept = counts[x_ind : valid_rows[-1] + 1, y_ind : valid_cols[-1] + 1]
            give_mask(new_src.raster, kept)
        carry_alpha(src.raster, new_src.raster)
        # Preserve the source CRS from its WKT rather than round-tripping
        # through src.epsg: a custom CRS with no EPSG (e.g. a spherical-earth
        # GRIB GEOGCS) has no resolvable code, so passing epsg=src.epsg would
        # relabel — or, before issue #403 was fixed, crash on — the output.
        # A source without a CRS gives a result without one: nothing says that its
        # coordinates are degrees.
        if src.crs:
            new_src.crs = src.crs
        carry_packing(src._raster, new_src._raster)
        return new_src

    def _crop_antimeridian(
        self,
        bbox: Bbox,
        crs: Any,
        touch: bool,
    ) -> Dataset:
        """Crop with a geographic bbox whose ``west > east`` crosses the antimeridian.

        Splits the bbox at the grid's longitude seam (``180`` on a ``-180..180``
        grid, ``360`` on a ``0..360`` grid), crops each ``west < east`` half through
        the normal path, and concatenates the halves along longitude into one
        contiguous raster. A half that falls outside the dataset's longitude extent
        is skipped, so a single-sided overlap returns just that half.

        Args:
            bbox: ``(west, south, east, north)`` with ``west > east``.
            crs: The bbox CRS (defaults to the dataset's own upstream).
            touch: Forwarded to the per-half crop.

        Returns:
            Dataset: The cropped strip spanning the seam.

        Raises:
            ValueError: The bbox does not overlap the dataset's longitude extent.
        """
        # _crop_seam_halves is shared with the NetCDFBase Selection engine and returns
        # Any accordingly; here crop_half/merge_halves are both Dataset-returning,
        # so the result is a Dataset.
        return cast(
            "Dataset",
            _crop_seam_halves(
                self._ds,
                bbox,
                lambda half: self.crop(bbox=half, epsg=crs, touch=touch),
                self._merge_lon_halves,
            ),
        )

    def _merge_lon_halves(self, west_part: Dataset, east_part: Dataset) -> Dataset:
        """Concatenate two longitude-adjacent crops into one contiguous raster.

        `west_part` (the pre-seam half) sits to the left and `east_part` (the
        wrapped half past the seam) to its right; the merged raster keeps
        `west_part`'s north-up geotransform, so the linear longitude mapping simply
        continues past the seam (e.g. 170..180 then 180..190).

        Args:
            west_part: Crop of the pre-seam half.
            east_part: Crop of the post-seam half.

        Returns:
            Dataset: The concatenated raster.
        """
        return _stitch_lon_halves(self._ds, west_part, east_part)

    def _crop_from_bbox(
        self,
        bbox: Bbox | list[float],
        mask: GeoDataFrame | FeatureCollection | None,
        epsg: Any,
        touch: bool,
    ) -> Dataset | FeatureCollection:
        """Resolve a `crop(bbox=...)` request to a finished crop or a cutline mask.

        Handles the three bbox outcomes so :meth:`crop` stays flat: an
        antimeridian-crossing geographic box is split and cropped, an eligible
        axis-aligned box is cropped by the windowed fast path, and anything else is
        wrapped in a one-row :class:`FeatureCollection` for the cutline warp.

        Args:
            bbox (Bbox | list[float]):
                `(west, south, east, north)` in the CRS named by `epsg`.
            mask (GeoDataFrame | FeatureCollection | None):
                The caller's `mask` argument, rejected here if also supplied.
            epsg (Any):
                CRS for `bbox`; defaults to the dataset's own CRS when `None`.
            touch (bool):
                Forwarded to the fast path / warp (`True` enables the fast path).

        Returns:
            Dataset | FeatureCollection:
                A finished :class:`Dataset` crop (antimeridian or fast path), or a
                :class:`FeatureCollection` for the caller to warp.

        Raises:
            ValueError: Both `mask` and `bbox` were supplied.
        """
        if mask is not None:
            raise ValueError("crop accepts either `mask` or `bbox`, not both")
        # `.epsg` is None for a no-EPSG CRS (e.g. geostationary); fall back to the WKT
        # so a bbox in the grid's own CRS is still honoured (#706).
        crs = (
            epsg
            if epsg is not None
            else require_crs_spec(
                self._ds.epsg, self._ds.crs, "crop by a bbox without an explicit epsg="
            )
        )
        west, _, east, _ = bbox
        crs_geo = bool(crs) and sr_from_user_input(crs).IsGeographic()
        ds_epsg = self._ds.epsg
        ds_geo = ds_epsg is not None and sr_from_user_input(ds_epsg).IsGeographic()
        if west > east and crs_geo and ds_geo:
            # bbox is validated 4-long above; tuple(bbox) loses that fixed arity
            # statically (it may start as a list), so restore it.
            bbox_4 = cast(Bbox, tuple(bbox))
            _require_antimeridian_seam(self._ds, bbox_4)
            return self._crop_antimeridian(bbox_4, crs, touch)
        # Fast path: an axis-aligned box in the source CRS is just a window, so read
        # only that window instead of warping a cutline over the whole source (#957).
        # Falls through to the warp path when it does not apply (reprojection, a rotated
        # grid, or a degenerate/off-grid box).
        if touch:
            windowed = self._crop_bbox_windowed(bbox, crs)
            if windowed is not None:
                return windowed
        return FeatureCollection.from_bbox(bbox, epsg=crs)

    def crop(
        self,
        mask: GeoDataFrame | FeatureCollection | None = None,
        touch: bool = True,
        *,
        bbox: Bbox | list[float] | None = None,
        epsg: Any = None,
        all_touched: bool = False,
    ) -> Dataset:
        """Crop dataset using a polygon mask, a raster mask, or a bbox tuple.

            Crop/Clip the Dataset object using a polygon/raster — or, as a
            convenience, a plain `(west, south, east, north)` bbox tuple
            in some EPSG (no need to wrap it in a :class:`FeatureCollection`
            by hand).

        Args:
            mask (GeoDataFrame | Dataset | None):
                GeoDataFrame with a polygon geometry, or a Dataset object.
                Mutually exclusive with `bbox`; exactly one of the two must
                be supplied. Polygons without a CRS are read in the CRS of the
                raster.
            touch (bool):
                What `False` leaves out. With a polygon, a cell is kept when the polygon holds its
                centre, and `False` also leaves out a cell that sticks out of the bounding box of
                the polygon. To keep the cells that the polygon only touches, pass
                `all_touched=True`. With a `bbox`, `True` keeps every cell that the box overlaps
                and `False` those that lie wholly in it. A raster mask takes no notice of it.
                Default is True.
            bbox (Bbox | list[float] | None, keyword-only):
                `(west, south, east, north)` quadruple in the CRS named by
                `epsg`. Internally wrapped in a one-row
                :class:`FeatureCollection` and routed through the same polygon
                path. Mutually exclusive with `mask`. A *geographic* bbox with
                `west > east` (the STAC convention for an antimeridian-crossing
                area, e.g. `(170, -10, -170, 10)`) is split at the 180°/360°
                seam, each half cropped, and the halves stitched into one
                contiguous strip whose longitudes continue past the seam
                (`170..190`). Works for `-180..180` and `0..360` grids.
                Behaviour change: a *geographic* `west > east` bbox is read as
                the STAC antimeridian convention (rather than raising
                `bbox must satisfy west < east`) — but only when the dataset's
                longitude extent actually reaches the 180 seam. On a *regional*
                grid that does not reach the seam (e.g. Europe, lon `-10..40`) a
                `west > east` bbox cannot be a genuine crossing, so it raises a
                clear error instead of silently returning a truncated crop —
                catching a transposed / typo'd bbox. A *projected* `west > east`
                bbox is still validated and raises, since the antimeridian has no
                meaning off a geographic CRS.
            epsg (Any, keyword-only):
                CRS for `bbox` — anything `geopandas` accepts for `crs=`
                (EPSG int, `"EPSG:4326"`, WKT, `pyproj.CRS`). Defaults to
                the dataset's own CRS, so a bbox in the dataset's native CRS
                needs no extra argument; pass it explicitly for a bbox in a
                different CRS (the standard reprojection path takes care of it).
            all_touched (bool, keyword-only):
                Keep every cell that the polygon touches, and not only those whose centre it holds.
                A polygon that is smaller than a cell then gives the cell it is in, where it would
                otherwise find nothing to crop to. A `bbox` does this already. Default is False.

        Returns:
            Dataset:
                A new cropped Dataset.

        Hint:
            - If the mask is a dataset with multi-bands, the `crop` method will use the first band as the mask.

        Note:
            The result has the CRS of this raster. If the raster has none, neither has
            the result, whatever the CRS of the mask.

        Note:
            A `bbox` crop keeps **every pixel the box overlaps** (the all-touched
            convention :meth:`Dataset.io.read_array` uses for `bbox=`), which for a box not
            aligned to pixel edges can be up to one pixel wider per side than a
            polygon `mask=` crop, which goes by the cell centres unless
            `all_touched=True` is given. When the box
            is axis-aligned in the dataset's own CRS (no `epsg` reprojection, no
            antimeridian split, a north-up grid, `touch=True`) it is cropped by
            reading only that pixel window straight from the source, so a small crop
            out of a very large or `/vsicurl` raster reads only the AOI instead of
            the full source. Ineligible cases (a reprojecting bbox, a rotated grid)
            fall back to the cutline warp, run all-touched so the result matches the
            windowed path; `touch=False` keeps the entirely-inside cutline crop.

        Note:
            **The result declares the value its excluded cells hold, which is not
            always the source's.** A band whose own sentinel is storable keeps it and
            nothing changes. A band that declares none, or one that it cannot store --
            `NaN` on an integer band -- has one derived against its own data: the
            first value that fits the dtype and occurs nowhere in the cells of the
            crop, written into the excluded cells and declared on the output, so they
            cannot be read back as measurements. Bands of one type share that value.
            A floating band always gets `NaN`. A polygon and a raster `mask` answer
            the same way.

            Finding the value reads the cells of the crop once more, for a band of
            whole numbers only. Declare a no-data value on the raster to avoid that.

            A band that uses every such value, such as a byte image that holds all
            256, has none to spare. A polygon crop then marks the excluded cells
            with a mask: they hold `0`, and `io.read_array(masked=True)` leaves them
            out. A raster `mask` raises a `NoDataValueError`.

            The `bbox=` windowed fast path excludes no cell inside the rectangle it
            reads, so it writes no fill and declares nothing new. The same box falling
            back to the cutline warp *does* exclude cells; two routes to one region can
            therefore report a different `no_data_value`, for a band that declared
            none to begin with.

            A declared value of `Int64` or `UInt64` beyond 2**53 is a further
            exception on the cutline route. `-dstnodata` reaches GDAL as a C double,
            which such a value does not survive, so the cells outside the polygon are
            left as GDAL fills them, and undeclared.

        Raises:
            NoDataValueError: A band holds every candidate sentinel, so no value is
                free to mark the cells a raster `mask` excludes. Note this does **not**
                derive from `ValueError`.
            AlignmentError: A raster `mask` does not share the dataset's grid.
            TypeError: `mask` is not a `Dataset`, `FeatureCollection` or
                `GeoDataFrame`.
            ValueError: `all_touched=True` is given with `touch=False`, or with a raster `mask`.
                With `touch=False`, no whole cell lies inside the bounding box of the polygon.
                Otherwise, no cell that holds data is kept.

        Examples:
            - Crop the raster using a polygon mask.

              - The polygon covers 4 cells in the 3rd and 4th rows and 3rd and 4th column `arr[2:4, 2:4]`, so the result
                dataset will have the same number of bands `4`, 2 rows and 2 columns.
              - First, create the dataset to have 4 bands, 10 rows and 10 columns; the dataset has a cell size of 0.05
                degree, the top left corner of the dataset is (0, 0).

              ```python
              >>> import numpy as np
              >>> import geopandas as gpd
              >>> from shapely.geometry import Polygon
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> arr = np.random.rand(4, 10, 10)
              >>> cell_size = 0.05
              >>> top_left_corner = (0, 0)
              >>> dataset = Dataset.from_array(
              ...     arr,
              ...     geo_ref=GeoReference(top_left_corner=top_left_corner, cell_size=cell_size, epsg=4326),
              ... )

              ```
            - Second, create the polygon using shapely polygon, and use the xmin, ymin, xmax, ymax = [0.1, -0.2, 0.2 -0.1]
                to cover the 4 cells.

                ```python
                >>> mask = gpd.GeoDataFrame(geometry=[Polygon([(0.1, -0.1), (0.1, -0.2), (0.2, -0.2), (0.2, -0.1)])], crs=4326)

                ```
            - Pass the `geodataframe` to the crop method using the `mask` parameter.

              ```python
              >>> cropped_dataset = dataset.spatial.crop(mask=mask)

              ```
            - Check the cropped dataset:

              ```python
              >>> print(cropped_dataset.shape)
              (4, 2, 2)
              >>> print(cropped_dataset.geotransform)
              (0.1, 0.05, 0.0, -0.1, 0.0, -0.05)
              >>> print(cropped_dataset.io.read_array(band=0))# doctest: +SKIP
              [[0.00921161 0.90841171]
               [0.355636   0.18650262]]
              >>> print(arr[0, 2:4, 2:4])# doctest: +SKIP
              [[0.00921161 0.90841171]
               [0.355636   0.18650262]]

              ```
            - Crop a raster using another raster mask:

              - Create a mask dataset with the same extent of the polygon we used in the previous example.

              ```python
              >>> geotransform = (0.1, 0.05, 0.0, -0.1, 0.0, -0.05)
              >>> mask_dataset = Dataset.from_array(
              ...     np.random.rand(2, 2),
              ...     geo_ref=GeoReference(geo=geotransform, epsg=4326),
              ... )

              ```
            - Then use the mask dataset to crop the dataset.

              ```python
              >>> cropped_dataset_2 = dataset.spatial.crop(mask=mask_dataset)
              >>> print(cropped_dataset_2.shape)
              (4, 2, 2)

              ```
            - Check the cropped dataset:

              ```python
              >>> print(cropped_dataset_2.geotransform)
              (0.1, 0.05, 0.0, -0.1, 0.0, -0.05)
              >>> print(cropped_dataset_2.io.read_array(band=0))# doctest: +SKIP
              [[0.00921161 0.90841171]
               [0.355636   0.18650262]]
              >>> print(arr[0, 2:4, 2:4])# doctest: +SKIP
               [[0.00921161 0.90841171]
               [0.355636   0.18650262]]

              ```

            - Keep every cell that a polygon touches. This one holds the centres of four cells and
              overlaps all sixteen:

              ```python
              >>> import geopandas as gpd
              >>> import numpy as np
              >>> from shapely.geometry import box
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> raster = Dataset.from_array(
              ...     np.arange(16.0).reshape(4, 4),
              ...     geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
              ... )
              >>> basin = gpd.GeoDataFrame(geometry=[box(0.6, 0.6, 3.4, 3.4)], crs=4326)
              >>> raster.spatial.crop(basin).shape
              (1, 2, 2)
              >>> raster.spatial.crop(basin, all_touched=True).shape
              (1, 4, 4)

              ```

            - `touch=False` leaves out the cells that stick out of the bounding box of the polygon:

              ```python
              >>> import geopandas as gpd
              >>> import numpy as np
              >>> from shapely.geometry import box
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> raster = Dataset.from_array(
              ...     np.arange(16.0).reshape(4, 4),
              ...     geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
              ... )
              >>> area = gpd.GeoDataFrame(geometry=[box(0.4, 0.4, 3.0, 3.0)], crs=4326)
              >>> raster.spatial.crop(area).io.read_array().tolist()
              [[4.0, 5.0, 6.0], [8.0, 9.0, 10.0], [12.0, 13.0, 14.0]]
              >>> raster.spatial.crop(area, touch=False).io.read_array().tolist()
              [[5.0, 6.0], [9.0, 10.0]]

              ```
            - Crop using a `(west, south, east, north)` bbox tuple instead of
              a hand-built `FeatureCollection` (the bbox CRS defaults to the
              dataset's own):

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> arr_int = np.arange(100, dtype="int16").reshape(10, 10)
              >>> dataset_bbox = Dataset.from_array(
              ...     arr_int,
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> cropped_bbox = dataset_bbox.spatial.crop(bbox=(0.1, -0.2, 0.2, -0.1))
              >>> cropped_bbox.shape
              (1, 2, 2)
              >>> cropped_bbox.epsg
              4326

              ```

            - Crop across the antimeridian with a `west > east` geographic bbox
              (STAC convention); the two sides are stitched into one contiguous
              strip whose longitudes continue past the 180° seam:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> grid = Dataset.from_array(
              ...     np.arange(180 * 360, dtype="float32").reshape(180, 360),
              ...     geo_ref=GeoReference(top_left_corner=(-180.0, 90.0), cell_size=1.0, epsg=4326),
              ... )
              >>> strip = grid.spatial.crop(bbox=(170.0, -10.0, -170.0, 10.0))
              >>> strip.shape
              (1, 20, 20)
              >>> strip.total_bounds.tolist()
              [170.0, -10.0, 190.0, 10.0]

              ```

            - A mask of two fields keeps the rows between them, so every cell stays in its
              place. Here each cell holds the number of its row:

              ```python
              >>> import geopandas as gpd
              >>> import numpy as np
              >>> from shapely.geometry import box
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> rows = np.repeat(np.arange(6.0)[:, None], 4, axis=1)
              >>> raster = Dataset.from_array(
              ...     rows,
              ...     geo_ref=GeoReference(top_left_corner=(0, 6), cell_size=1.0, epsg=4326),
              ...     no_data_value=-9999.0,
              ... )
              >>> fields = gpd.GeoDataFrame(geometry=[box(0, 5, 4, 6), box(0, 0, 4, 1)], crs=4326)
              >>> raster.spatial.crop(fields).io.read_array()[:, 0].tolist()
              [0.0, -9999.0, -9999.0, -9999.0, -9999.0, 5.0]

              ```

            - Polygons without a CRS are read in the CRS of the raster:

              ```python
              >>> import geopandas as gpd
              >>> import numpy as np
              >>> from shapely.geometry import box
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> rows = np.repeat(np.arange(6.0)[:, None], 4, axis=1)
              >>> raster = Dataset.from_array(
              ...     rows,
              ...     geo_ref=GeoReference(top_left_corner=(0, 6), cell_size=1.0, epsg=4326),
              ...     no_data_value=-9999.0,
              ... )
              >>> plain = gpd.GeoDataFrame(geometry=[box(1, 1, 3, 3)])
              >>> raster.spatial.crop(plain).io.read_array().tolist()
              [[3.0, 3.0], [4.0, 4.0]]

              ```

            - The cells outside a polygon are no-data, also when the raster declares no no-data
              value. The result then declares one that the data does not use:

              ```python
              >>> import geopandas as gpd
              >>> import numpy as np
              >>> from shapely.geometry import Polygon
              >>> from pyramids.dataset import Dataset, GeoReference
              >>> sevens = Dataset.from_array(
              ...     np.full((4, 4), 7, dtype="int16"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
              ...     no_data_value=None,
              ... )
              >>> triangle = gpd.GeoDataFrame(geometry=[Polygon([(0, 0), (4.2, 0), (0, 4.2)])], crs=4326)
              >>> cropped = sevens.spatial.crop(triangle)
              >>> int(cropped.no_data_value[0])
              -9999
              >>> for row in cropped.io.read_array().tolist():
              ...     print(row)
              [7, -9999, -9999, -9999]
              [7, 7, -9999, -9999]
              [7, 7, 7, -9999]
              [7, 7, 7, 7]

              ```

            - Supplying both `mask` and `bbox` is rejected:

              ```python
              >>> import numpy as np
              >>> from pyramids.dataset import Dataset
              >>> from pyramids.feature import FeatureCollection
              >>> dataset_excl = Dataset.from_array(
              ...     np.zeros((4, 5), dtype="int16"),
              ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=0.05, epsg=4326),
              ... )
              >>> fc = FeatureCollection.from_bbox((0.0, -0.1, 0.1, 0.0), epsg=4326)
              >>> try:
              ...     dataset_excl.spatial.crop(mask=fc, bbox=(0.0, -0.1, 0.1, 0.0))
              ... except ValueError as exc:
              ...     print("not both" in str(exc))
              True

              ```

        """
        check_all_touched(mask, touch, all_touched)
        bbox_mask = False
        if bbox is not None:
            # Resolve the bbox: a completed crop (antimeridian split or windowed fast
            # path) is returned as-is; otherwise it yields a FeatureCollection to warp.
            resolved = self._crop_from_bbox(bbox, mask, epsg, touch)
            if isinstance(resolved, RasterBase):
                return cast("Dataset", resolved)
            mask = resolved
            bbox_mask = True
        if mask is None:
            raise TypeError(
                "crop requires a `mask` (GeoDataFrame / FeatureCollection / "
                "Dataset) or a `bbox` (west, south, east, north) tuple"
            )
        if isinstance(mask, GeoDataFrame):
            # A bbox that fell through the fast path (reprojection / rotated grid) still
            # crops by overlap, so its warp uses the all-touched cutline to match the fast
            # path; a user-supplied polygon mask keeps GDAL's centre-containment default,
            # unless `all_touched` asks for the other.
            dst = self._crop_with_polygon_warp(
                mask, touch=touch, cutline_all_touched=bbox_mask or all_touched
            )
        elif isinstance(mask, RasterBase):
            dst = self._crop_with_raster(mask)
        else:
            raise TypeError(
                "The second parameter: mask could be either GeoDataFrame or Dataset object"
            )

        return dst
