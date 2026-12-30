"""CF (Climate and Forecast) conventions utilities.

Pure functions for detecting, reading, writing, and validating
CF convention attributes on NetCDF files. Used by both the
structured-grid NetCDFBase class and the unstructured-grid
MeshDataset class.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

import numpy as np
from osgeo import gdal, osr

from pyramids.base._axes import X_AXIS_NAMES, Y_AXIS_NAMES
from pyramids.base.crs import sr_from_wkt
from pyramids.netcdf.utils import is_cf_time_units

logger = logging.getLogger(__name__)


def write_single_attr(
    target: Any,
    name: str,
    value: Any,
    *,
    overwrite: bool = False,
) -> None:
    """Write one attribute to a GDAL object (MDArray or Group).

    The single type dispatch every attribute writer in the package shares. Both
    `gdal.MDArray` and `gdal.Group` expose the same `CreateAttribute` interface, so this
    serves the MDArray writers, `write_global_attributes`, and
    `NetCDFBase.set_global_attribute` alike.

    Handles str, bool (stored as int32, since NetCDFBase has no bool type), int (int32, int64
    when it does not fit, text beyond that), float, a non-empty numeric `list`/`tuple` (written
    as a real CF vector attribute rather than its Python repr), and fallback-to-string for
    everything else. NumPy numbers, alone or in an array or a sequence, are written as the Python
    numbers they hold.

    Exceptions propagate. Callers that want the per-attribute "skip and log" behaviour wrap
    the call themselves — `_write_attrs` does, `set_global_attribute` deliberately does not.

    Args:
        target: A GDAL MDArray or Group with `CreateAttribute`.
        name: Attribute name.
        value: Attribute value.
        overwrite: When True, delete any attribute of that name first, making the write an
            upsert. GDAL refuses to create a duplicate, so without this an existing
            attribute is *not* replaced. Defaults to False.
    """
    if overwrite:
        try:
            target.DeleteAttribute(name)
        except RuntimeError:
            pass  # nosec B110 - no attribute of that name to replace
    shape, data_type, native = _attribute_form(value)
    target.CreateAttribute(name, shape, data_type).Write(native)


def _attribute_form(value: Any) -> tuple[list[int], gdal.ExtendedDataType, Any]:
    """How an attribute value is stored: its shape, its GDAL type and the value to write.

    Args:
        value: The value as the caller gave it.

    Returns:
        tuple: The shape (empty for a scalar), the type, and the value as plain Python.
    """
    native = _native_numbers(value)
    shape: list[int] = []
    number: int | None = None
    if isinstance(native, bool):
        number, native = gdal.GDT_Int32, int(native)
    elif isinstance(native, int) and -(2**63) <= native < 2**63:
        # GDAL clamps a value that does not fit the type instead of refusing it.
        number = gdal.GDT_Int32 if -(2**31) <= native < 2**31 else gdal.GDT_Int64
    elif isinstance(native, float):
        number = gdal.GDT_Float64
    elif (
        isinstance(native, (list, tuple))
        and native
        and isinstance(native[0], (int, float))
    ):
        # A numeric sequence is a CF vector attribute (`valid_range`, `bounds`), so it
        # is written as Float64[n]. Stringifying it would emit the Python repr and make
        # the file CF-invalid.
        number, shape, native = gdal.GDT_Float64, [len(native)], list(native)
    else:
        native = str(native)
    data_type = (
        gdal.ExtendedDataType.CreateString()
        if number is None
        else gdal.ExtendedDataType.Create(number)
    )
    return shape, data_type, native


def _native_numbers(value: Any) -> Any:
    """`value` with NumPy numbers, alone or in an array or a sequence, as Python ones.

    Args:
        value: Any attribute value.

    Returns:
        Any: The Python number, the list of them, or `value` unchanged.
    """
    native = value
    if isinstance(value, (np.generic, np.ndarray)):
        if value.dtype.kind in "biuf":
            native = value.tolist()
    elif isinstance(value, (list, tuple)):
        if any(isinstance(item, np.generic) for item in value):
            native = [_native_numbers(item) for item in value]
    return native


def _write_attrs(target: Any, attrs: dict[str, Any]) -> None:
    """Write a dict of attributes to a GDAL object (MDArray or Group).

    Logs a DEBUG message and skips attributes that can't be written (e.g. due to GDAL
    driver limitations or type mismatches), so one bad attribute never fails a whole write.

    Writes are **not** upserts: GDAL refuses to create an attribute that already exists, so
    a key already present on `target` is skipped with a DEBUG log rather than replaced.

    Args:
        target: A GDAL MDArray or Group with CreateAttribute.
        attrs: Dict of attribute names to values.
    """
    for key, value in attrs.items():
        try:
            write_single_attr(target, key, value)
        except Exception as e:
            logger.debug(f"Failed to write attribute '{key}': {e}")


def write_attributes_to_md_array(
    md_arr: gdal.MDArray,
    attrs: dict[str, Any],
) -> None:
    """Write a dict of attributes to a GDAL MDArray.

    Handles str, bool, int, float, and list values. Silently skips
    attributes that can't be written (GDAL limitation). Bool values
    are stored as int32 (1/0) since NetCDFBase has no boolean type.

    Args:
        md_arr: The GDAL MDArray to write attributes to.
        attrs: Dict of attribute names to values.
    """
    _write_attrs(md_arr, attrs)


def _apply_md_array_attrs(md_arr: gdal.MDArray, attrs: dict[str, Any]) -> None:
    """Write MDArray attributes, routing the CF `units` through `SetUnit`.

    GDAL's netCDF writer moves the CF `units` attribute onto the MDArray's own
    unit slot; if we also write it as a regular attribute it is dropped on the
    next `CreateCopy`. Split it out so the round trip is lossless.

    Args:
        md_arr: The target multidimensional array.
        attrs: Attributes to attach; a `units` key is applied via `SetUnit`.
    """
    if not attrs:
        return
    remaining = dict(attrs)
    unit = remaining.pop("units", None)
    if unit is not None:
        md_arr.SetUnit(str(unit))
    if remaining:
        write_attributes_to_md_array(md_arr, remaining)


def build_coordinate_attrs(
    dim_name: str,
    is_geographic: bool | None = True,
    units: str | bytes | None = None,
) -> dict[str, str]:
    """Generate CF-compliant attributes for a coordinate variable.

    Maps dimension names to the appropriate CF `axis`,
    `standard_name`, `long_name`, and `units` attributes
    based on whether the CRS is geographic or projected.

    Dimension names are **case-normalized** (lowered) before
    matching, so `"X"`, `"x"`, and `"Lon"` all match the
    X-axis pattern.

    Args:
        dim_name: Dimension name (e.g. `"x"`, `"y"`, `"lat"`,
            `"lon"`, `"time"`). Case-insensitive.
        is_geographic: True if the CRS is geographic (lon/lat), False if
            projected (easting/northing in metres), or `None` when the
            dataset has no CRS. `None` writes only the `axis` attribute:
            claiming degrees or metres would assert a georeference the data
            does not have, which is the same class of fabrication ARC-26
            removed on the read side.
        units: The units that the coordinate has already. Only units such as
            `"days since 2001-01-01"` make a dimension called `time` or `t` a
            time axis: CF gives the units of a time no default, so numbers
            that nobody dated get a `long_name` and nothing else. They are
            not among the attributes returned.

    Returns:
        Dict of CF attribute names to string values. Empty dict
        if the dimension name is not recognized.

    Examples:
        - Dated steps are a time axis:

          ```python
          >>> from pyramids.netcdf.cf import build_coordinate_attrs
          >>> build_coordinate_attrs("time", units="days since 2001-01-01")
          {'long_name': 'time', 'axis': 'T', 'standard_name': 'time'}

          ```
        - Undated ones are numbers:

          ```python
          >>> from pyramids.netcdf.cf import build_coordinate_attrs
          >>> build_coordinate_attrs("time")
          {'long_name': 'time'}

          ```
    """
    name_lower = dim_name.lower()
    attrs: dict[str, str] = {}

    if name_lower in ("x", "lon", "longitude"):
        attrs["axis"] = "X"
        if is_geographic is None:
            # No CRS: write the axis role only. Asserting degrees or
            # metres here would claim a georeference the data lacks.
            pass
        elif is_geographic:
            attrs["standard_name"] = "longitude"
            attrs["long_name"] = "longitude"
            attrs["units"] = "degrees_east"
        else:
            attrs["standard_name"] = "projection_x_coordinate"
            attrs["long_name"] = "x coordinate of projection"
            attrs["units"] = "m"
    elif name_lower in ("y", "lat", "latitude"):
        attrs["axis"] = "Y"
        if is_geographic is None:
            # No CRS: write the axis role only. Asserting degrees or
            # metres here would claim a georeference the data lacks.
            pass
        elif is_geographic:
            attrs["standard_name"] = "latitude"
            attrs["long_name"] = "latitude"
            attrs["units"] = "degrees_north"
        else:
            attrs["standard_name"] = "projection_y_coordinate"
            attrs["long_name"] = "y coordinate of projection"
            attrs["units"] = "m"
    elif name_lower in ("time", "t"):
        attrs["long_name"] = "time"
        if is_cf_time_units(units):
            attrs["axis"] = "T"
            attrs["standard_name"] = "time"
    elif name_lower in ("z", "lev", "level", "depth", "height"):
        attrs["axis"] = "Z"
        attrs["long_name"] = dim_name

    return attrs


def write_global_attributes(
    rg: gdal.Group,
    attrs: dict[str, Any],
) -> None:
    """Write a dict of attributes to a GDAL root group.

    Handles the types :func:`write_single_attr` does. Bool values are stored
    as int32. Silently skips attributes that can't be written.

    Args:
        rg: The GDAL root group to write attributes to.
        attrs: Dict of attribute names to values.
    """
    _write_attrs(rg, attrs)


_GDAL_PROJ_TO_CF: dict[str, str] = {
    "Transverse_Mercator": "transverse_mercator",
    "Lambert_Conformal_Conic_1SP": "lambert_conformal_conic",
    "Lambert_Conformal_Conic_2SP": "lambert_conformal_conic",
    "Albers_Conic_Equal_Area": "albers_conical_equal_area",
    "Mercator_1SP": "mercator",
    "Mercator_2SP": "mercator",
    "Polar_Stereographic": "polar_stereographic",
    "Stereographic": "stereographic",
    "Lambert_Azimuthal_Equal_Area": "lambert_azimuthal_equal_area",
    "Azimuthal_Equidistant": "azimuthal_equidistant",
    "Orthographic": "orthographic",
    "Geostationary_Satellite": "geostationary",
    "Sinusoidal": "sinusoidal",
    "Cylindrical_Equal_Area": "lambert_cylindrical_equal_area",
    "Vertical Perspective": "vertical_perspective",
}

_FALSE_ORIGIN = (("false_easting", 0.0), ("false_northing", 0.0))
_PROJECTION_ORIGIN = (
    ("latitude_of_projection_origin", 0.0),
    ("longitude_of_projection_origin", 0.0),
)
_CENTRAL_MERIDIAN = ("longitude_of_central_meridian", 0.0)
_SCALE_AT_ORIGIN = ("scale_factor_at_projection_origin", 1.0)

#: For each CF grid mapping, the `osr.SpatialReference` setter that builds it and the CF parameters
#: the setter takes, in its order, each with its default. Both directions use it: the reader calls
#: the setter, and the writer asks the CRS for the same parameters. `standard_parallel_1`,
#: `standard_parallel_2` and `latitude_of_true_scale` are not CF names: `_projection_values` derives
#: them on read, `_extract_proj_params` turns them back on write.
_CF_GRID_MAPPINGS: dict[str, tuple[str, tuple[tuple[str, float], ...]]] = {
    "transverse_mercator": (
        "SetTM",
        (
            ("latitude_of_projection_origin", 0.0),
            _CENTRAL_MERIDIAN,
            ("scale_factor_at_central_meridian", 1.0),
            *_FALSE_ORIGIN,
        ),
    ),
    "lambert_conformal_conic": (
        "SetLCC",
        (
            ("standard_parallel_1", 0.0),
            ("standard_parallel_2", 0.0),
            ("latitude_of_projection_origin", 0.0),
            _CENTRAL_MERIDIAN,
            *_FALSE_ORIGIN,
        ),
    ),
    "albers_conical_equal_area": (
        "SetACEA",
        (
            ("standard_parallel_1", 0.0),
            ("standard_parallel_2", 0.0),
            ("latitude_of_projection_origin", 0.0),
            _CENTRAL_MERIDIAN,
            *_FALSE_ORIGIN,
        ),
    ),
    "mercator": (
        "SetMercator",
        (
            ("standard_parallel_1", 0.0),
            ("longitude_of_projection_origin", 0.0),
            _SCALE_AT_ORIGIN,
            *_FALSE_ORIGIN,
        ),
    ),
    "polar_stereographic": (
        "SetPS",
        (
            ("latitude_of_true_scale", 90.0),
            ("straight_vertical_longitude_from_pole", 0.0),
            _SCALE_AT_ORIGIN,
            *_FALSE_ORIGIN,
        ),
    ),
    "stereographic": (
        "SetStereographic",
        (*_PROJECTION_ORIGIN, _SCALE_AT_ORIGIN, *_FALSE_ORIGIN),
    ),
    "lambert_azimuthal_equal_area": ("SetLAEA", (*_PROJECTION_ORIGIN, *_FALSE_ORIGIN)),
    "orthographic": ("SetOrthographic", (*_PROJECTION_ORIGIN, *_FALSE_ORIGIN)),
    "azimuthal_equidistant": ("SetAE", (*_PROJECTION_ORIGIN, *_FALSE_ORIGIN)),
    "geostationary": (
        "SetGEOS",
        (
            ("longitude_of_projection_origin", 0.0),
            ("perspective_point_height", 35785831.0),
            *_FALSE_ORIGIN,
        ),
    ),
    "sinusoidal": (
        "SetSinusoidal",
        (("longitude_of_projection_origin", 0.0), *_FALSE_ORIGIN),
    ),
    "lambert_cylindrical_equal_area": (
        "SetCEA",
        (("standard_parallel_1", 0.0), _CENTRAL_MERIDIAN, *_FALSE_ORIGIN),
    ),
    "vertical_perspective": (
        "SetVerticalPerspective",
        (
            *_PROJECTION_ORIGIN,
            ("height_of_projection_origin", 0.0),
            ("perspective_point_height", 0.0),
            *_FALSE_ORIGIN,
        ),
    ),
}


#: What GDAL calls each parameter of `_CF_GRID_MAPPINGS`. `GetProjParm` resolves its own aliases,
#: such as `latitude_of_center` for `latitude_of_origin`.
_GDAL_PARAMETERS: dict[str, str] = {
    "false_easting": osr.SRS_PP_FALSE_EASTING,
    "false_northing": osr.SRS_PP_FALSE_NORTHING,
    "latitude_of_projection_origin": osr.SRS_PP_LATITUDE_OF_ORIGIN,
    "latitude_of_true_scale": osr.SRS_PP_LATITUDE_OF_ORIGIN,
    "longitude_of_central_meridian": osr.SRS_PP_CENTRAL_MERIDIAN,
    "longitude_of_projection_origin": osr.SRS_PP_CENTRAL_MERIDIAN,
    "perspective_point_height": osr.SRS_PP_SATELLITE_HEIGHT,
    "scale_factor_at_central_meridian": osr.SRS_PP_SCALE_FACTOR,
    "scale_factor_at_projection_origin": osr.SRS_PP_SCALE_FACTOR,
    "standard_parallel_1": osr.SRS_PP_STANDARD_PARALLEL_1,
    "standard_parallel_2": osr.SRS_PP_STANDARD_PARALLEL_2,
    "straight_vertical_longitude_from_pole": osr.SRS_PP_CENTRAL_MERIDIAN,
}

#: GDAL names the parameters of a vertical perspective CRS after EPSG, and no alias helps. CF has no
#: name for the height of the origin, so the writer leaves it out.
_GDAL_PERSPECTIVE_PARAMETERS: dict[str, str] = {
    "false_easting": "False easting",
    "false_northing": "False northing",
    "latitude_of_projection_origin": "Latitude of topocentric origin",
    "longitude_of_projection_origin": "Longitude of topocentric origin",
    "perspective_point_height": "Viewpoint height",
}

#: Parameters written only when the CRS sets them to something other than zero. A CRS without one
#: must not gain it from the table's default.
_OPTIONAL_PARAMETERS: dict[str, frozenset[str]] = {
    "mercator": frozenset({"standard_parallel_1", "scale_factor_at_projection_origin"}),
    "polar_stereographic": frozenset({"scale_factor_at_projection_origin"}),
}


def srs_from_wkt(crs_wkt: str | None) -> osr.SpatialReference | None:
    """Parse a WKT string into an OGR SpatialReference, or None when absent/malformed.

    A shared, defensive parser for the CF writers: a falsy, unparseable, or non-string
    ``crs_wkt`` degrades to None (write an un-georeferenced file) rather than raising.
    pyramids enables ``osr.UseExceptions()`` at import, so a malformed WKT raises
    ``RuntimeError`` here (older GDAL returns a non-zero code instead) and a non-string
    input raises ``TypeError`` — all degrade to None.

    Args:
        crs_wkt: A CRS WKT string, or None when the caller has no CRS.

    Returns:
        osr.SpatialReference or None: The parsed reference, or None when ``crs_wkt`` is
        falsy or does not parse.
    """
    result: osr.SpatialReference | None = None
    if crs_wkt:
        srs = osr.SpatialReference()
        try:
            if srs.ImportFromWkt(crs_wkt) == 0:
                result = srs
        except (RuntimeError, TypeError):
            # A malformed WKT (RuntimeError under osr.UseExceptions, else a non-zero
            # code) or a non-str input degrades to no CRS rather than crashing the write.
            result = None
    return result


def srs_to_grid_mapping(
    srs: osr.SpatialReference,
) -> tuple[str, dict[str, Any]]:
    """Convert an OGR SpatialReference to CF grid_mapping name and params.

    Returns the CF `grid_mapping_name` and a dict of CF projection
    parameters (including `crs_wkt` for interoperability). For
    geographic CRS (no projection), returns `"latitude_longitude"`
    with only ellipsoid parameters.

    Args:
        srs: An OGR SpatialReference object.

    Returns:
        Tuple of `(grid_mapping_name, params_dict)`.
    """
    params: dict[str, Any] = {}
    params["crs_wkt"] = srs.ExportToWkt()
    params["semi_major_axis"] = srs.GetSemiMajor()
    inv_flat = srs.GetInvFlattening()
    if inv_flat > 0:
        params["inverse_flattening"] = inv_flat

    proj_name = srs.GetAttrValue("PROJECTION")
    if proj_name is None:
        grid_mapping_name = "latitude_longitude"
    elif proj_name in _GDAL_PROJ_TO_CF:
        grid_mapping_name = _GDAL_PROJ_TO_CF[proj_name]
        params.update(_extract_proj_params(srs, grid_mapping_name))
    else:
        logger.warning(
            f"Projection '{proj_name}' is not in the CF grid mapping table. "
            f"Only crs_wkt will be written for CRS interoperability."
        )
        grid_mapping_name = "latitude_longitude"

    return grid_mapping_name, params


def grid_mapping_var_attrs(srs: osr.SpatialReference) -> dict[str, Any]:
    """CF grid-mapping variable attributes for a CRS (``grid_mapping_name`` + params).

    Wraps :func:`srs_to_grid_mapping` for the hand-rolled grid-mapping writers (GeoZarr and
    UGRID): returns ``{"grid_mapping_name": ..., <CF params incl crs_wkt>}`` when the
    projection is recognized (or the CRS is geographic), and an empty dict for a *projected*
    CRS outside the CF table — where ``srs_to_grid_mapping`` falls back to
    ``"latitude_longitude"`` and stamping it would mislabel a metre grid as lon/lat. The
    caller merges these onto its grid-mapping variable without overwriting attributes it
    already set (e.g. ``crs_wkt``).

    Args:
        srs: An OGR SpatialReference.

    Returns:
        dict: The grid-mapping attributes to merge, or ``{}`` for an unrecognized
        projected CRS.
    """
    gm_name, gm_params = srs_to_grid_mapping(srs)
    if srs.IsProjected() and gm_name == "latitude_longitude":
        return {}
    return {"grid_mapping_name": gm_name, **gm_params}


def _extract_proj_params(
    srs: osr.SpatialReference, grid_mapping_name: str
) -> dict[str, Any]:
    """The CF projection parameters of a CRS, by the table the reader builds one from.

    Args:
        srs: A projected CRS.
        grid_mapping_name: Its CF name, a key of `_CF_GRID_MAPPINGS`.

    Returns:
        dict[str, Any]: The CF parameter names and their values.
    """
    names = (
        _GDAL_PERSPECTIVE_PARAMETERS
        if grid_mapping_name == "vertical_perspective"
        else _GDAL_PARAMETERS
    )
    optional = _OPTIONAL_PARAMETERS.get(grid_mapping_name, frozenset()) | {
        name for name, _ in _FALSE_ORIGIN
    }
    _, arguments = _CF_GRID_MAPPINGS[grid_mapping_name]
    values: dict[str, Any] = {}
    for key, default in arguments:
        if key in names:
            value = srs.GetProjParm(names[key], 0.0 if key in optional else default)
            if key not in optional or not math.isclose(value, 0.0):
                values[key] = value

    if grid_mapping_name == "polar_stereographic":
        _name_the_pole(values)
    elif grid_mapping_name == "geostationary":
        values["latitude_of_projection_origin"] = srs.GetProjParm(
            osr.SRS_PP_LATITUDE_OF_ORIGIN, 0.0
        )
        values["sweep_angle_axis"] = "x" if "+sweep=x" in srs.ExportToProj4() else "y"
    _join_parallels(values, grid_mapping_name)
    return values


def _join_parallels(values: dict[str, Any], grid_mapping_name: str) -> None:
    """Replace the table's two parallels by CF's one `standard_parallel`, in place.

    Args:
        values: The parameters read from the CRS.
        grid_mapping_name: The CF name. A Lambert conformal conic CRS with two equal parallels has
            one, where Albers always gives the pair.
    """
    parallels = [
        values.pop(key)
        for key in ("standard_parallel_1", "standard_parallel_2")
        if key in values
    ]
    if grid_mapping_name == "lambert_conformal_conic" and parallels[0] == parallels[1]:
        parallels = parallels[:1]
    if parallels:
        values["standard_parallel"] = parallels if len(parallels) > 1 else parallels[0]


def _name_the_pole(values: dict[str, Any]) -> None:
    """Give a polar stereographic CRS its pole and its latitude of true scale, in place.

    GDAL keeps the latitude of true scale in `latitude_of_origin`. CF wants the pole there, and a
    true-scale latitude other than the pole in `standard_parallel` (#1964).

    Args:
        values: The parameters read from the CRS.
    """
    true_scale = values.pop("latitude_of_true_scale")
    values["latitude_of_projection_origin"] = math.copysign(90.0, true_scale)
    if not math.isclose(abs(true_scale), 90.0):
        values.pop("scale_factor_at_projection_origin", None)
        values["standard_parallel"] = true_scale


def grid_mapping_to_srs(
    grid_mapping_name: str,
    params: dict[str, Any],
) -> osr.SpatialReference:
    """Convert CF grid_mapping attributes to an OGR SpatialReference.

    Tries `crs_wkt` first (fast path). Falls back to reconstructing
    the SRS from individual CF parameters.

    Args:
        grid_mapping_name: CF `grid_mapping_name` attribute value.
        params: All attributes from the grid_mapping variable.

    Returns:
        osr.SpatialReference: The reconstructed spatial reference.

    Raises:
        ValueError: No `crs_wkt` is available and the grid mapping cannot be built from its
            parameters. That is so for `rotated_latitude_longitude`, `oblique_mercator` and any
            name CF does not define, and for a `lambert_cylindrical_equal_area` that gives a scale
            factor and no `standard_parallel`.

    Examples:
        - A polar stereographic CRS that is true to scale at 70 degrees north:
            ```python
            >>> from pyramids.netcdf.cf import grid_mapping_to_srs
            >>> srs = grid_mapping_to_srs(
            ...     "polar_stereographic",
            ...     {
            ...         "latitude_of_projection_origin": 90.0,
            ...         "straight_vertical_longitude_from_pole": -45.0,
            ...         "standard_parallel": 70.0,
            ...     },
            ... )
            >>> srs.ExportToProj4().split()[:4]
            ['+proj=stere', '+lat_0=90', '+lat_ts=70', '+lon_0=-45']

            ```
        - A name that cannot be built asks for `crs_wkt`:
            ```python
            >>> from pyramids.netcdf.cf import grid_mapping_to_srs
            >>> grid_mapping_to_srs("oblique_mercator", {})
            Traceback (most recent call last):
                ...
            ValueError: Unsupported CF grid_mapping_name: 'oblique_mercator'. Include crs_wkt ...

            ```

    See Also:
        srs_to_grid_mapping: The other direction.
    """
    crs_wkt = params.get("crs_wkt")
    if crs_wkt:
        srs = sr_from_wkt(crs_wkt)
    else:
        srs = _build_srs_from_cf_params(grid_mapping_name, params)

    return srs


def _build_srs_from_cf_params(
    grid_mapping_name: str,
    params: dict[str, Any],
) -> osr.SpatialReference:
    """Reconstruct SRS from CF grid_mapping parameters (no crs_wkt).

    Args:
        grid_mapping_name: CF grid_mapping_name value.
        params: CF projection parameter dict.

    Returns:
        osr.SpatialReference
    """
    srs = osr.SpatialReference()

    semi_major = params.get("semi_major_axis", 6378137.0)
    inv_flat = params.get("inverse_flattening", 298.257223563)
    earth_radius = params.get("earth_radius")

    if earth_radius is not None:
        srs.SetGeogCS("GCS", "Datum", "Sphere", float(earth_radius), 0.0)
    else:
        srs.SetGeogCS(
            params.get("geographic_crs_name", "GCS_unknown"),
            params.get("horizontal_datum_name", "unknown"),
            params.get("reference_ellipsoid_name", "unknown"),
            float(semi_major),
            float(inv_flat),
        )

    if grid_mapping_name in _CF_GRID_MAPPINGS:
        setter, arguments = _CF_GRID_MAPPINGS[grid_mapping_name]
        values = _projection_values(grid_mapping_name, params)
        getattr(srs, setter)(
            *(float(values.get(key, default)) for key, default in arguments)
        )
        if grid_mapping_name == "geostationary" and _sweeps_x(params):
            srs = _with_x_sweep(srs)
    elif grid_mapping_name != "latitude_longitude":
        # `latitude_longitude` is geographic and sets no projection parameters,
        # so it is accepted as a no-op; any other name is unsupported.
        raise ValueError(
            f"Unsupported CF grid_mapping_name: {grid_mapping_name!r}. "
            f"Include crs_wkt in the grid_mapping variable."
        )

    return srs


def _projection_values(
    grid_mapping_name: str, params: dict[str, Any]
) -> dict[str, Any]:
    """`params` with the values `_CF_GRID_MAPPINGS` names but CF does not.

    Args:
        grid_mapping_name: A key of `_CF_GRID_MAPPINGS`.
        params: The CF parameters.

    Returns:
        dict[str, Any]: The parameters, plus the two standard parallels and, for a polar
        stereographic CRS, the latitude of true scale.

    Raises:
        ValueError: A cylindrical equal-area CRS declares a scale factor and no standard parallel.
            GDAL builds it from the parallel only, so the scale would be lost.
    """
    first, second = _two_standard_parallels(params)
    values = {**params, "standard_parallel_1": first, "standard_parallel_2": second}
    declared = "standard_parallel" in params
    scale = params.get("scale_factor_at_projection_origin", 1.0)
    if grid_mapping_name == "polar_stereographic":
        origin = params.get("latitude_of_projection_origin")
        if declared:
            # CF gives the parallel *or* the scale factor. The parallel already fixes the scale,
            # and the pole decides the hemisphere when the parallel is written without its sign.
            pole = first if origin is None else origin
            values["latitude_of_true_scale"] = math.copysign(first, pole)
            values["scale_factor_at_projection_origin"] = 1.0
        elif origin is not None:
            values["latitude_of_true_scale"] = origin
    elif (
        grid_mapping_name == "lambert_cylindrical_equal_area"
        and not declared
        and not math.isclose(scale, 1.0)
    ):
        raise ValueError(
            "A lambert_cylindrical_equal_area grid mapping with only a scale factor is not "
            "supported. Include standard_parallel or crs_wkt in the grid_mapping variable."
        )
    return values


def _sweeps_x(params: dict[str, Any]) -> bool:
    """Whether a geostationary mapping sweeps about the x axis, as GOES-R does.

    Args:
        params: The CF parameters. `fixed_angle_axis` names the other axis, so `"y"` there means
            the same as `sweep_angle_axis="x"`.

    Returns:
        bool: `True` for an x sweep. `False` for a y sweep, or when neither attribute is given.
    """
    sweep = _coerce_cf_attr(params.get("sweep_angle_axis"))
    fixed = _coerce_cf_attr(params.get("fixed_angle_axis"))
    return bool(sweep == "x" or (sweep is None and fixed == "y"))


def _with_x_sweep(srs: osr.SpatialReference) -> osr.SpatialReference:
    """A geostationary CRS with its sweep axis changed from y to x.

    `SetGEOS` has no argument for the axis. In WKT2 it is part of the method's name.

    Args:
        srs: The CRS `SetGEOS` built.

    Returns:
        osr.SpatialReference: The same CRS, sweeping about x.
    """
    wkt = srs.ExportToWkt(["FORMAT=WKT2_2019"])
    return sr_from_wkt(wkt.replace("(Sweep Y)", "(Sweep X)"))


def _two_standard_parallels(params: dict[str, Any]) -> tuple[float, float]:
    """Return the two CF standard parallels, normalizing a scalar to a pair.

    A ``standard_parallel`` given as a scalar becomes ``(sp, sp)``; a
    single-element list repeats its value for the second parallel.
    """
    sp = params.get("standard_parallel", [0.0, 0.0])
    if isinstance(sp, (int, float)):
        sp = [sp, sp]
    return sp[0], (sp[1] if len(sp) > 1 else sp[0])


_STDNAME_TO_AXIS: dict[str, str] = {
    "latitude": "Y",
    "longitude": "X",
    "time": "T",
    "projection_x_coordinate": "X",
    "projection_y_coordinate": "Y",
    "grid_latitude": "Y",
    "grid_longitude": "X",
    "height": "Z",
    "altitude": "Z",
    "depth": "Z",
    "air_pressure": "Z",
}

#: The names of the axes `pyramids.base._axes` does not cover: it holds the horizontal ones.
_OTHER_AXIS_NAMES: dict[str, str] = {
    "time": "T",
    "lev": "Z",
    "level": "Z",
    "depth": "Z",
    "height": "Z",
    "z": "Z",
}


def _coerce_cf_attr(value: Any) -> Any:
    """Normalize a CF attribute value for axis matching.

    GDAL stores attributes faithfully, so a value can arrive as a length-1 list (an
    array-valued ``axis = ["X"]``) or a whitespace-padded string (``"X "``). Unwrap a
    length-1 ``list``/``tuple`` and strip surrounding whitespace so such values classify
    the same as their scalar / clean form; other values pass through unchanged.

    Args:
        value: The raw attribute value (string, length-1 sequence, or anything else).

    Returns:
        The unwrapped/stripped value, or the original value when no normalization applies.
    """
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, str):
        value = value.strip()
    return value


def detect_axis(
    name: str,
    attrs: dict[str, Any],
    units: str | None = None,
) -> str | None:
    """Detect CF axis type from a variable's attributes.

    Applies heuristics in priority order:
    1. Explicit `axis` attribute (`"X"`, `"Y"`, `"Z"`, `"T"`)
    2. `standard_name` lookup against CF conventions
    3. Unit string matching (`degrees_north` -> Y, etc.)
    4. The variable's name (`lat` -> Y, `rlon` -> X). The horizontal names are those of
       `pyramids.base._axes`, which every reader shares.

    Args:
        name: Variable or dimension short name.
        attrs: Variable attribute dictionary. Attribute *names* are matched
            case-insensitively (`Axis`/`AXIS` are treated as `axis`), since
            GDAL preserves the on-disk key casing and some writers capitalize them.
        units: Unit string (separate from attrs for flexibility).

    Returns:
        One of `"X"`, `"Y"`, `"Z"`, `"T"`, or None.

    Examples:
        - An explicit `axis` attribute wins over everything else:
            ```python
            >>> from pyramids.netcdf.cf import detect_axis
            >>> detect_axis("foo", {"axis": "X"})
            'X'

            ```
        - A `standard_name` is matched against the CF table:
            ```python
            >>> detect_axis("foo", {"standard_name": "latitude"})
            'Y'

            ```
        - A `units` string of the form `<period> since <epoch>` marks a time axis:
            ```python
            >>> detect_axis("foo", {"units": "days since 1970-01-01"})
            'T'

            ```
        - With no attributes, the variable *name* is matched by pattern:
            ```python
            >>> detect_axis("lon", {})
            'X'

            ```
        - Attribute *names* are matched case-insensitively, so capitalized keys
            (e.g. `Axis`) still classify the coordinate:
            ```python
            >>> detect_axis("foo", {"Axis": "Y"})
            'Y'

            ```
        - An unrecognized name with no usable attributes returns `None`:
            ```python
            >>> detect_axis("ensemble", {}) is None
            True

            ```
    """
    result: str | None = None

    # CF attribute names are conventionally lowercase, but some writers emit
    # capitalized keys (e.g. ``Axis``, ``Standard_Name``, ``Units``). Match the
    # attribute *names* case-insensitively so attribute-based detection is not
    # silently skipped — GDAL preserves the on-disk key casing, and the values
    # below are already case-folded where it matters.
    if attrs:
        attrs = {
            (k.lower() if isinstance(k, str) else k): _coerce_cf_attr(v)
            for k, v in attrs.items()
        }

    axis = attrs.get("axis")
    if isinstance(axis, str) and axis.strip().upper() in ("X", "Y", "Z", "T"):
        result = axis.strip().upper()
    else:
        result = _detect_axis_from_metadata(name, attrs, units)

    return result


def _axis_from_units(unit_str: Any) -> str | None:
    """Map a CF ``units`` string to an axis code (Y/X/T), or None.

    Args:
        unit_str: A candidate CF ``units`` value.

    Returns:
        ``"Y"`` for degrees-north units, ``"X"`` for degrees-east units,
        ``"T"`` for a ``<period> since <epoch>`` time unit, else ``None``.
    """
    axis: str | None = None
    if isinstance(unit_str, str):
        unit_lower = unit_str.lower().strip()
        if unit_lower in ("degrees_north", "degree_north", "degree_n", "degrees_n"):
            axis = "Y"
        elif unit_lower in ("degrees_east", "degree_east", "degree_e", "degrees_e"):
            axis = "X"
        elif is_cf_time_units(unit_str):
            axis = "T"
    return axis


def _detect_axis_from_metadata(
    name: str, attrs: dict[str, Any], units: str | None
) -> str | None:
    """Detect a CF axis from standard_name, then units, then name pattern.

    Applied (in priority order) when no explicit ``axis`` attribute is present.

    Args:
        name: Variable or dimension short name.
        attrs: Case-folded attribute dictionary.
        units: Unit string passed separately from ``attrs``.

    Returns:
        One of ``"X"``, ``"Y"``, ``"Z"``, ``"T"``, or ``None``.
    """
    stdname = attrs.get("standard_name")
    result = _STDNAME_TO_AXIS.get(stdname.lower()) if isinstance(stdname, str) else None
    if result is None:
        result = _axis_from_units(units or attrs.get("units"))
    if result is None:
        result = _axis_from_name(name)
    return result


def _axis_from_name(name: str) -> str | None:
    """The axis a variable's or dimension's name stands for, or `None`.

    Args:
        name: The name, in any case.

    Returns:
        str | None: `"X"`, `"Y"`, `"Z"`, `"T"` or `None`.
    """
    lowered = name.lower().strip()
    axis: str | None
    if lowered in X_AXIS_NAMES:
        axis = "X"
    elif lowered in Y_AXIS_NAMES:
        axis = "Y"
    else:
        axis = _OTHER_AXIS_NAMES.get(lowered)
    return axis


def classify_variables(
    variables: dict[str, Any],
    dimensions: dict[str, Any],
) -> dict[str, str]:
    """Classify each variable's CF role by cross-referencing attributes.

    Must be called AFTER all variables are collected.

    Args:
        variables: Dict of `{name: VariableInfo}` from metadata.
        dimensions: Dict of `{name: DimensionInfo}` from metadata.

    Returns:
        Dict of `{variable_name: cf_role_string}`.
    """
    dim_names: set[str] = set()
    for d in dimensions.values():
        dim_names.add(d.name)
        dim_names.add(d.full_name.lstrip("/"))

    refs = _collect_reference_vars(variables)

    roles: dict[str, str] = {}
    for name, var in variables.items():
        roles[name] = _classify_one(name, var.attributes, dim_names, refs)

    return roles


def _parse_cell_measures(cell_measures: Any) -> set[str]:
    """Parse a CF ``cell_measures`` string into its measure-variable names.

    The standard measure keywords (``area``, ``volume``) are skipped; a
    non-string input yields an empty set.
    """
    result: set[str] = set()
    if isinstance(cell_measures, str):
        for token in cell_measures.replace(":", " ").split():
            if token not in ("area", "volume"):
                result.add(token)
    return result


def _collect_reference_vars(variables: dict[str, Any]) -> dict[str, set[str]]:
    """Collect names referenced by other variables, grouped by CF role.

    Scans every variable's attributes and returns the sets of names referenced
    as ``bounds``, ``cell_measures``, ``ancillary_variables`` and (auxiliary)
    ``coordinates`` variables.

    Returns:
        Dict with keys ``"bounds"`` / ``"cell_measure"`` / ``"ancillary"`` /
        ``"aux_coord"``, each mapping to a set of referenced variable names.
    """
    refs: dict[str, set[str]] = {
        "bounds": set(),
        "cell_measure": set(),
        "ancillary": set(),
        "aux_coord": set(),
    }
    for var in variables.values():
        attrs = var.attributes
        bounds_ref = attrs.get("bounds")
        if isinstance(bounds_ref, str):
            refs["bounds"].add(bounds_ref)
        refs["cell_measure"] |= _parse_cell_measures(attrs.get("cell_measures"))
        av = attrs.get("ancillary_variables")
        if isinstance(av, str):
            refs["ancillary"].update(av.split())
        coords = attrs.get("coordinates")
        if isinstance(coords, str):
            refs["aux_coord"].update(coords.split())
    return refs


def _classify_one(
    name: str,
    attrs: dict[str, Any],
    dim_names: set[str],
    refs: dict[str, set[str]],
) -> str:
    """Return the CF role for a single variable.

    Applies the role precedence used by :func:`classify_variables`:
    grid-mapping, bounds, cell-measure, ancillary, mesh-topology, connectivity,
    (dimension) coordinate, auxiliary coordinate, then plain data.
    """
    short_name = name.lstrip("/")
    if "grid_mapping_name" in attrs:
        role = "grid_mapping"
    elif short_name in refs["bounds"] or name in refs["bounds"]:
        role = "bounds"
    elif short_name in refs["cell_measure"] or name in refs["cell_measure"]:
        role = "cell_measure"
    elif short_name in refs["ancillary"] or name in refs["ancillary"]:
        role = "ancillary"
    elif is_mesh_topology(attrs):
        role = "mesh_topology"
    elif _is_connectivity(attrs):
        role = "connectivity"
    elif short_name in dim_names:
        role = "coordinate"
    elif short_name in refs["aux_coord"] or name in refs["aux_coord"]:
        role = "auxiliary_coordinate"
    else:
        role = "data"
    return role


def is_mesh_topology(attrs: dict[str, Any]) -> bool:
    """Check if attributes indicate a UGRID mesh topology variable.

    A variable qualifies either by declaring `cf_role = "mesh_topology"`, or by
    carrying both `topology_dimension` and `node_coordinates` -- the pair a mesh
    needs to describe itself even when `cf_role` was omitted.

    Public because the UGRID reader asks the same question; it kept its own copy
    of this rule until both were shown to agree on every input.

    Args:
        attrs: The variable's attributes.

    Returns:
        bool: True when the attributes mark a UGRID mesh-topology variable.

    Examples:
        - A mesh declared the usual way, by its `cf_role`:
            ```python
            >>> from pyramids.netcdf.cf import is_mesh_topology
            >>> is_mesh_topology({"cf_role": "mesh_topology", "topology_dimension": 2})
            True

            ```
        - A mesh that omits `cf_role` is still recognised from the pair of
          attributes it must carry anyway:
            ```python
            >>> from pyramids.netcdf.cf import is_mesh_topology
            >>> is_mesh_topology(
            ...     {"topology_dimension": 2, "node_coordinates": "node_x node_y"}
            ... )
            True

            ```
        - An ordinary data variable, and a mesh missing half the pair, are not:
            ```python
            >>> from pyramids.netcdf.cf import is_mesh_topology
            >>> is_mesh_topology({"standard_name": "air_temperature"})
            False
            >>> is_mesh_topology({"topology_dimension": 2})
            False

            ```

    See Also:
        classify_variables: Assigns every variable in a store its CF role,
            of which mesh topology is one.
    """
    cf_role = attrs.get("cf_role", "")
    has_topo = "topology_dimension" in attrs and "node_coordinates" in attrs
    return cf_role == "mesh_topology" or has_topo


def _is_connectivity(attrs: dict[str, Any]) -> bool:
    """Check if attributes indicate a UGRID connectivity variable."""
    cf_role = attrs.get("cf_role", "")
    return isinstance(cf_role, str) and "connectivity" in cf_role


#: The CF version every file this package writes claims to conform to. Lower than the newest
#: version the reader takes, below: reading a version needs only that its files open, while
#: claiming one says every rule of it is met.
#:
#: Last checked in December 2026 (#2051), on 36 files from all four writers, with
#: `compliance-checker` 6.1.0 and the list of requirements that CF publishes for each version.
#: No file breaks a rule of CF-1.9 to CF-1.11 that it does not break in CF-1.8 too, and the
#: packing meets the stricter rules of CF-1.11. The claim stays as it is because some files break
#: two rules that all four versions share. Labels that neither rise nor fall all the way are written
#: as they are, with a warning. And `crop`, `to_crs` and `resample` call the new axes `y` and `x`,
#: while the attribute `coordinates` still names the `latitude` and `longitude` of the source.
#: Coordinates of type `int64` are the one difference: CF-1.8 does not allow them, and CF-1.9 does.
#:
#: `cfchecker` 4.1.0 cannot help here: asked for a version after CF-1.8 it checks CF-1.8.
CF_CONVENTIONS_WRITTEN = "CF-1.8"

#: The newest CF version the reader has been tested against; a newer one is read with a warning.
_MAX_TESTED_CF_VERSION = "1.11"


def parse_conventions(conventions_str: str | None) -> dict[str, str]:
    """Parse a Conventions global attribute string.

    Logs a warning if the CF version is higher than the highest
    tested version (`1.11`).

    Args:
        conventions_str: Space-separated conventions string, e.g.
            `"CF-1.8 UGRID-1.0 Deltares-0.10"`.

    Returns:
        Dict of `{convention_name: version_string}`.
    """
    result: dict[str, str] = {}
    if conventions_str:
        for token in conventions_str.split():
            if "-" in token:
                name, _, version = token.partition("-")
                result[name] = version
            else:
                result[token] = ""
        cf_version = result.get("CF")
        if cf_version is not None:
            try:
                parts = cf_version.split(".")
                tested_parts = _MAX_TESTED_CF_VERSION.split(".")
                if [int(p) for p in parts] > [int(p) for p in tested_parts]:
                    logger.warning(
                        f"CF version {cf_version} is newer than the "
                        f"highest tested version "
                        f"({_MAX_TESTED_CF_VERSION}). "
                        f"Some features may not be supported."
                    )
            except (ValueError, TypeError):
                pass
    return result


def parse_cell_methods(cell_methods_str: str) -> list[dict[str, str]]:
    """Parse a CF `cell_methods` attribute string.

    Args:
        cell_methods_str: CF cell_methods string, e.g.
            `"time: mean area: sum where land"`.

    Returns:
        List of dicts with keys `"dimensions"`, `"method"`,
        and optionally `"where"` and `"over"`.

    Examples:
        - A single dimension and method:
            ```python
            >>> parse_cell_methods("time: mean")
            [{'dimensions': 'time', 'method': 'mean'}]

            ```
        - Several dimensions sharing one method are all captured:
            ```python
            >>> parse_cell_methods("lat: lon: mean")
            [{'dimensions': 'lat lon', 'method': 'mean'}]

            ```
        - Independent entries, with a `where` qualifier:
            ```python
            >>> parse_cell_methods("time: mean area: sum where land")
            [{'dimensions': 'time', 'method': 'mean'}, {'dimensions': 'area', 'method': 'sum', 'where': 'land'}]

            ```
    """
    results: list[dict[str, str]] = []
    # A cell_methods entry is `name: [name: ...] method [where ...] [over ...]` — one OR MORE
    # `name:` groups precede the method. Capturing them as a single group and splitting on `:` lets
    # `"lat: lon: mean"` parse to dimensions `lat lon` / method `mean` instead of mis-reading `lon`
    # as the method (ARC-30). The `where`/`over` qualifiers are parsed from the text between one
    # method and the next entry so the core pattern stays simple.
    entry_pattern = r'((?:\w+\s*:\s*)+)(\w+)'
    matches = list(re.finditer(entry_pattern, cell_methods_str))
    for idx, match in enumerate(matches):
        dims = " ".join(
            part.strip() for part in match.group(1).split(":") if part.strip()
        )
        entry: dict[str, str] = {
            "dimensions": dims,
            "method": match.group(2),
        }
        tail_end = (
            matches[idx + 1].start()
            if idx + 1 < len(matches)
            else len(cell_methods_str)
        )
        tail = cell_methods_str[match.end() : tail_end]
        where = re.search(r"\bwhere\s+(\w+)", tail)
        if where:
            entry["where"] = where.group(1)
        over = re.search(r"\bover\s+(\w+)", tail)
        if over:
            entry["over"] = over.group(1)
        results.append(entry)
    return results


def apply_valid_range_mask(
    arr: Any,
    valid_min: float | None = None,
    valid_max: float | None = None,
    valid_range: tuple | list | None = None,
    fill_value: float = float("nan"),
) -> Any:
    """Mask values outside the CF valid range.

    Values below `valid_min` or above `valid_max` are replaced
    with `fill_value`.

    Args:
        arr: Input numpy array.
        valid_min: Minimum valid value.
        valid_max: Maximum valid value.
        valid_range: `[min, max]`. Overrides valid_min/max.
        fill_value: Replacement value. Defaults to NaN.

    Returns:
        A copy of `arr` with out-of-range values replaced.
    """
    if valid_range is not None:
        valid_min = valid_range[0]
        valid_max = valid_range[1]
    result = arr.astype(float).copy()
    if valid_min is not None:
        result[result < valid_min] = fill_value
    if valid_max is not None:
        result[result > valid_max] = fill_value
    return result


def decode_flags(
    value: int,
    flag_values: list | None = None,
    flag_meanings: list[str] | None = None,
    flag_masks: list[int] | None = None,
) -> list[str]:
    """Decode a CF flag value to human-readable label(s).

    Supports three CF flag modes:

    1. **Mutually exclusive** (flag_values + flag_meanings):
       Returns the single meaning matching the value.
    2. **Boolean / bit-field** (flag_masks + flag_meanings):
       Returns a list of meanings for active bits.
    3. **Combined** (flag_masks + flag_values + flag_meanings):
       Returns meanings where `(value & mask) == flag_value`.

    Args:
        value: The integer flag value to decode.
        flag_values: List of possible flag values (1:1 with meanings).
        flag_meanings: List of human-readable meaning strings.
        flag_masks: List of bit masks for boolean flags.

    Returns:
        list[str]: List of matching meaning strings. Returns
        `["unknown"]` if no match or no meanings provided.
    """
    result: list[str] = ["unknown"]

    # A None flag_meanings has no labels to resolve, so keep the ["unknown"]
    # default; every branch below indexes flag_meanings.
    if flag_meanings is not None:
        if flag_masks is not None and flag_values is not None:
            matched = _decode_combined(value, flag_values, flag_meanings, flag_masks)
        elif flag_masks is not None:
            matched = _decode_bitfield(value, flag_meanings, flag_masks)
        elif flag_values is not None:
            matched = _decode_exclusive(value, flag_values, flag_meanings)
        else:
            matched = []
        if matched:
            result = matched

    return result


def _decode_combined(
    value: int,
    flag_values: list,
    flag_meanings: list[str],
    flag_masks: list[int],
) -> list[str]:
    """Combined CF flags: meanings where ``(value & mask) == flag_value``.

    Args:
        value: The integer flag value being decoded.
        flag_values: Per-flag expected values (1:1 with meanings).
        flag_meanings: Human-readable meaning strings.
        flag_masks: Per-flag bit masks (1:1 with meanings).

    Returns:
        Matching meanings, empty if none match.
    """
    return [
        flag_meanings[i]
        for i in range(len(flag_meanings))
        if i < len(flag_masks)
        and i < len(flag_values)
        and (value & flag_masks[i]) == flag_values[i]
    ]


def _decode_bitfield(
    value: int, flag_meanings: list[str], flag_masks: list[int]
) -> list[str]:
    """Boolean/bit-field CF flags: meanings whose mask bit is set in ``value``.

    Args:
        value: The integer flag value being decoded.
        flag_meanings: Human-readable meaning strings.
        flag_masks: Per-flag bit masks (1:1 with meanings).

    Returns:
        Matching meanings, empty if none match.
    """
    return [
        flag_meanings[i]
        for i in range(len(flag_meanings))
        if i < len(flag_masks) and (value & flag_masks[i]) != 0
    ]


def _decode_exclusive(
    value: int, flag_values: list, flag_meanings: list[str]
) -> list[str]:
    """Mutually exclusive CF flags: the single meaning matching ``value``.

    Args:
        value: The integer flag value being decoded.
        flag_values: Per-flag values (1:1 with meanings).
        flag_meanings: Human-readable meaning strings.

    Returns:
        A single-element list with the first matching meaning, empty if none.
    """
    matched: list[str] = []
    for i, fv in enumerate(flag_values):
        if fv == value and i < len(flag_meanings):
            matched = [flag_meanings[i]]
            break
    return matched


def validate_cf(
    global_attrs: dict[str, Any],
    variables: dict[str, Any],
    dimensions: dict[str, Any],
) -> list[str]:
    """Check for common CF compliance issues.

    Returns a list of warning/error messages. An empty list means
    the dataset passes basic CF checks. This is NOT a full
    cfchecker replacement — it covers the most common issues.

    Checks:
    1. `Conventions` attribute present and contains `"CF-"`
    2. Coordinate variables have `units`
    3. Time coordinates have `calendar`

    Limitation: Only checks dimension-coordinate variables (those
    whose name matches a dimension). Auxiliary coordinates referenced
    by the `coordinates` attribute on data variables are not
    validated.

    Args:
        global_attrs: Root-level attributes dict.
        variables: Dict of `{name: VariableInfo}` from metadata.
        dimensions: Dict of `{name: DimensionInfo}` from metadata.

    Returns:
        List of warning/error strings. Empty if compliant.
    """
    issues: list[str] = []

    conv = global_attrs.get("Conventions", "")
    if not isinstance(conv, str) or "CF-" not in conv:
        issues.append(
            "Missing or invalid 'Conventions' attribute. Should contain 'CF-1.X'."
        )

    dim_names = {d.name for d in dimensions.values()}
    for name, var in variables.items():
        short = name.lstrip("/")
        if short in dim_names:
            issues.extend(_check_coordinate_variable(short, var))

    return issues


def _check_coordinate_variable(short: str, var: Any) -> list[str]:
    """Return CF issues for a single dimension-coordinate variable.

    Checks that the coordinate carries a ``units`` attribute and, for a
    time coordinate (``units`` containing ``"since"``), that it also carries
    a ``calendar`` attribute.

    Args:
        short: Coordinate variable name with any leading ``/`` stripped.
        var: The ``VariableInfo`` for the coordinate.

    Returns:
        List of warning strings for this variable. Empty if compliant.
    """
    issues: list[str] = []
    if not var.attributes.get("units") and not var.unit:
        issues.append(f"Coordinate variable '{short}' has no 'units' attribute.")
    # A time coordinate may carry its unit only on the MDArray unit slot (`var.unit`), not as a
    # `units` attribute, so consult both when detecting the `<period> since <epoch>` form (ARC-30).
    units_val = var.attributes.get("units") or var.unit or ""
    if is_cf_time_units(units_val) and "calendar" not in var.attributes:
        issues.append(f"Time coordinate '{short}' has no 'calendar' attribute.")
    return issues
