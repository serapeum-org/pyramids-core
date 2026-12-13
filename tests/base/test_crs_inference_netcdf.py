"""Tests for which NetCDF dimensions may veto the CRS inference (ARC-26).

Split from `test_crs_less_semantics.py` when writing these fixtures needed the optional interop
engine. It no longer does -- they are written with GDAL's multidimensional API below (#1798) --
so the split is now only about subject matter, and the module is `core`.

Every fixture shape here was checked against the xarray-written original before the switch, by
comparing the value these tests actually assert, `NetCDFBase.read_file(path).epsg`:

    utm_aux_lonlat       xarray epsg=None    gdal epsg=None
    vertical_deptht      xarray epsg=4326    gdal epsg=4326
    winddir_data_units   xarray epsg=None    gdal epsg=None
    root_epsg_alone      xarray epsg=None    gdal epsg=None
    root_epsg_and_gt     xarray epsg=32636   gdal epsg=32636
    root_wkt_alone       xarray epsg=None    gdal epsg=None

That check matters more here than elsewhere: these assert an *inference outcome*, so a fixture
whose attributes differ subtly would still pass while testing something else.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base.crs import sr_from_epsg
from pyramids.netcdf import NetCDFBase

pytestmark = [pytest.mark.core]

_F64 = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
_F32 = gdal.ExtendedDataType.Create(gdal.GDT_Float32)
_TEXT = gdal.ExtendedDataType.CreateString()


def _attribute(target, key: str, value: str) -> None:
    """Attach one string attribute to a group or array.

    Args:
        target: The GDAL group or MDArray to attach to.
        key: Attribute name.
        value: Attribute value, written as text (CF attributes are strings here).
    """
    attribute = target.CreateAttribute(key, [], _TEXT)
    attribute.Write(value)
    del attribute


def _write_netcdf(path, dims, coords, data_vars, root_attrs=None) -> str:
    """Write a NetCDF store through GDAL's multidimensional API.

    Args:
        path: Destination `.nc` path.
        dims: `{dimension_name: size}`.
        coords: `{name: (values, attrs_or_None)}`, each a 1-D coordinate over its own
            same-named dimension.
        data_vars: `{name: (dimension_order, values, attrs_or_None)}`.
        root_attrs: Root-group attributes, e.g. `epsg` / `crs_wkt` / `GeoTransform`.

    Returns:
        str: `path`, for the caller to read back.
    """
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    handles = {
        name: root.CreateDimension(name, None, None, size)
        for name, size in dims.items()
    }
    for key, value in (root_attrs or {}).items():
        _attribute(root, key, str(value))
    for name, (values, attrs) in coords.items():
        array = root.CreateMDArray(name, [handles[name]], _F64)
        array.Write(np.asarray(values, "f8"))
        for key, value in (attrs or {}).items():
            _attribute(array, key, value)
        del array
    for name, (order, values, attrs) in data_vars.items():
        array = root.CreateMDArray(name, [handles[d] for d in order], _F32)
        array.Write(np.asarray(values, "f4"))
        for key, value in (attrs or {}).items():
            _attribute(array, key, value)
        del array
    for handle in list(handles.values()):
        del handle
    del handles, root
    dataset.Close()
    return str(path)


class TestNetCDFAxisClassification:
    """Tests for which NetCDF dimensions may veto the geographic inference.

    GDAL *guesses* a dimension is `VERTICAL` from metre units alone, so trusting
    that type discards exactly the metre axes the veto is built on (round-5 H1).
    """

    SIZES = {
        "x": 4,
        "y": 4,
        "lon": 4,
        "lat": 4,
        "deptht": 3,
        "olevel": 3,
        "nav_lev": 3,
        "lev": 3,
        "time": 2,
    }

    @classmethod
    def _write(cls, path, coords, dim_order):
        """Write a NetCDFBase with the given coordinate attributes and dimension order.

        Args:
            path: Destination `.nc` path.
            coords: `{coordinate_name: attrs}`, each over its own same-named dimension.
            dim_order: The data variable's dimension order.

        Returns:
            str: `path`.
        """
        return _write_netcdf(
            path,
            dims={name: cls.SIZES[name] for name in dim_order},
            coords={
                name: (np.arange(cls.SIZES[name], dtype="f8") + 1.0, attrs)
                for name, attrs in coords.items()
            },
            data_vars={
                "v": (
                    tuple(dim_order),
                    np.ones(tuple(cls.SIZES[d] for d in dim_order), "float32"),
                    None,
                )
            },
        )

    METRES = {"units": "m"}
    EAST = {"units": "degrees_east"}
    NORTH = {"units": "degrees_north"}

    @staticmethod
    def _write_utm_with_aux_lonlat(path):
        """Write a UTM NetCDF whose only degrees are 2-D auxiliary coordinates.

        The auxiliary arrays are named through `coordinates`, which is what makes
        them evidence. Without them the classic reader answers "no CRS" from the
        metadata alone and the multidim rule under test is never reached.
        """
        return _write_netcdf(
            path,
            dims={"y": 4, "x": 4},
            coords={
                "x": (
                    np.array([400000.0, 400030.0, 400060.0, 400090.0]),
                    {"units": "m"},
                ),
                "y": (
                    np.array([5000090.0, 5000060.0, 5000030.0, 5000000.0]),
                    {"units": "m"},
                ),
            },
            data_vars={
                "sst": (
                    ("y", "x"),
                    np.ones((4, 4), "float32"),
                    {"coordinates": "lon2d lat2d"},
                ),
                "lon2d": (("y", "x"), np.full((4, 4), 5.0), {"units": "degrees_east"}),
                "lat2d": (
                    ("y", "x"),
                    np.full((4, 4), 45.0),
                    {"units": "degrees_north"},
                ),
            },
        )

    def test_undeclared_metre_axes_still_veto(self, tmp_path):
        """A UTM grid whose x/y declare only `units = "m"` is not WGS 84.

        Test scenario:
            GDAL types both dimensions `VERTICAL` because their unit is metres,
            so trusting that type reads the grid as EPSG:4326 (round-5 H1).
        """
        path = self._write_utm_with_aux_lonlat(tmp_path / "utm.nc")
        assert NetCDFBase.read_file(path).epsg is None, (
            "a metre grid must not read as WGS 84"
        )

    @pytest.mark.parametrize("vertical", ["deptht", "olevel", "nav_lev"])
    def test_a_vertical_axis_in_metres_does_not_veto(self, tmp_path, vertical):
        """A depth axis in metres says nothing about the horizontal frame.

        Args:
            tmp_path: pytest temporary directory.
            vertical: Model-specific vertical-axis name under test.

        Test scenario:
            Names no allow-list covers, on a grid whose horizontal axes are
            degrees (round-4 M2).
        """
        path = self._write(
            tmp_path / f"{vertical}.nc",
            {"lon": self.EAST, "lat": self.NORTH, vertical: self.METRES},
            [vertical, "lat", "lon"],
        )
        assert NetCDFBase.read_file(path).epsg == 4326, (
            f"{vertical} must not strip the CRS"
        )

    def test_a_vertical_axis_between_the_horizontal_ones(self, tmp_path):
        """The vertical axis need not be the outermost dimension.

        Test scenario:
            The `(lat, lev, lon)` layout of a real repo fixture, which refutes
            any rule keyed on dimension position.
        """
        path = self._write(
            tmp_path / "interleaved.nc",
            {"lon": self.EAST, "lat": self.NORTH, "lev": self.METRES},
            ["lat", "lev", "lon"],
        )
        assert NetCDFBase.read_file(path).epsg == 4326, (
            "an interleaved lev must not veto"
        )

    def test_degrees_on_data_variables_are_not_evidence(self, tmp_path):
        """A wind direction in degrees does not make a UTM NetCDFBase geographic.

        Test scenario:
            The multidim reader took every array's unit as evidence, so a NetCDFBase
            and the byte-equivalent GeoTIFF disagreed (round-5 M2).
        """
        path = _write_netcdf(
            tmp_path / "winddir.nc",
            dims={"y": 4, "x": 4},
            coords={
                # No units on the coordinates, so nothing vetoes: the only
                # degrees in the file are on the data variables, and whether
                # they count as evidence is exactly what this pins.
                "x": (np.array([400000.0, 400030.0, 400060.0, 400090.0]), None),
                "y": (np.array([5000090.0, 5000060.0, 5000030.0, 5000000.0]), None),
            },
            data_vars={
                "winddir": (
                    ("y", "x"),
                    np.ones((4, 4), "float32"),
                    {"units": "degrees_east"},
                ),
                "sunazi": (
                    ("y", "x"),
                    np.ones((4, 4), "float32"),
                    {"units": "degrees_north"},
                ),
            },
        )
        assert NetCDFBase.read_file(path).epsg is None, (
            "a data variable's units are not evidence"
        )


class TestGlobalAttributeProvenance:
    """Tests for which NetCDFBase root attributes may define the dataset's CRS.

    The geobox writer always emits `GeoTransform` beside `crs_wkt` / `epsg`, so
    that companion is what distinguishes our own file from a third-party store
    that happens to carry an attribute called `epsg` (round-5 M5).
    """

    @staticmethod
    def _write(path, attrs):
        """Write a UTM-gridded NetCDFBase carrying the given root attributes.

        Args:
            path: Destination `.nc` path.
            attrs: Root-group attributes under test, e.g. `epsg` / `crs_wkt` / `GeoTransform`.

        Returns:
            str: `path`.
        """
        return _write_netcdf(
            path,
            dims={"y": 4, "x": 4},
            coords={
                "x": (np.array([400000.0, 400030.0, 400060.0, 400090.0]), None),
                "y": (np.array([5000090.0, 5000060.0, 5000030.0, 5000000.0]), None),
            },
            data_vars={"v": (("y", "x"), np.ones((4, 4), "float32"), None)},
            root_attrs=attrs,
        )

    def test_an_epsg_attribute_alone_is_not_adopted(self, tmp_path):
        """A root `epsg` with no `GeoTransform` companion defines no CRS.

        Args:
            tmp_path: pytest temporary directory.

        Test scenario:
            A third-party store tagging itself `epsg = 32636` — a processing
            note, a source-data tag — must not become the dataset's CRS.
        """
        path = self._write(tmp_path / "foreign.nc", {"epsg": 32636})
        assert NetCDFBase.read_file(path).epsg is None, "a stray attribute is not a CRS"

    def test_an_epsg_attribute_beside_a_geotransform_is_adopted(self, tmp_path):
        """The pair the geobox writer emits together is adopted.

        Args:
            tmp_path: pytest temporary directory.

        Test scenario:
            The positive counterpart, so the gate cannot pass by refusing
            everything.
        """
        path = self._write(
            tmp_path / "ours.nc",
            {"epsg": 32636, "GeoTransform": "399985 30 0 5000075 0 -30"},
        )
        assert NetCDFBase.read_file(path).epsg == 32636, "our own pair must be adopted"

    def test_a_crs_wkt_attribute_alone_is_not_adopted(self, tmp_path):
        """The same rule applies to `crs_wkt`.

        Args:
            tmp_path: pytest temporary directory.
        """
        path = self._write(
            tmp_path / "wkt_only.nc", {"crs_wkt": sr_from_epsg(32636).ExportToWkt()}
        )
        assert NetCDFBase.read_file(path).epsg is None, "a stray crs_wkt is not a CRS"
