"""Tests for CF coordinate variable attributes on write (CF-2).

Tests that coordinate variables created by _create_dimension get
proper CF attributes (axis, standard_name, units, long_name).
"""

import warnings

import numpy as np
import pytest
from osgeo import gdal

from pyramids.netcdf import ExtraDimensions, GeoReference
from pyramids.netcdf.cf import build_coordinate_attrs
from pyramids.netcdf.netcdf import NetCDFBase
from pyramids.netcdf.utils import _without_the_axis_remark
from tests.netcdf.conftest import GEO, SEED

pytestmark = pytest.mark.core


class TestBuildCoordinateAttrs:
    """Tests for cf.build_coordinate_attrs."""

    @pytest.mark.parametrize(
        "dim_name, is_geo, expected_axis, expected_stdname, expected_units",
        [
            ("x", True, "X", "longitude", "degrees_east"),
            ("lon", True, "X", "longitude", "degrees_east"),
            ("longitude", True, "X", "longitude", "degrees_east"),
            ("x", False, "X", "projection_x_coordinate", "m"),
            ("y", True, "Y", "latitude", "degrees_north"),
            ("lat", True, "Y", "latitude", "degrees_north"),
            ("latitude", True, "Y", "latitude", "degrees_north"),
            ("y", False, "Y", "projection_y_coordinate", "m"),
            ("z", True, "Z", None, None),
            ("depth", True, "Z", None, None),
            ("level", True, "Z", None, None),
        ],
    )
    def test_known_dimensions(
        self, dim_name, is_geo, expected_axis, expected_stdname, expected_units
    ):
        """build_coordinate_attrs returns correct CF attrs for known dims.

        Test scenario:
            Each recognized dimension name should produce the correct
            axis, standard_name, and units combination.
        """
        attrs = build_coordinate_attrs(dim_name, is_geographic=is_geo)
        assert attrs["axis"] == expected_axis, (
            f"For {dim_name}: expected axis={expected_axis}, got {attrs.get('axis')}"
        )
        if expected_stdname is not None:
            assert attrs.get("standard_name") == expected_stdname, (
                f"For {dim_name}: expected standard_name={expected_stdname}, "
                f"got {attrs.get('standard_name')}"
            )
        if expected_units is not None:
            assert attrs.get("units") == expected_units, (
                f"For {dim_name}: expected units={expected_units}, "
                f"got {attrs.get('units')}"
            )

    @pytest.mark.parametrize("dim_name", ["time", "t", "TIME"])
    def test_a_time_axis_has_time_units(self, dim_name):
        """With them it is one, whatever the case of the name."""
        attrs = build_coordinate_attrs(dim_name, units="days since 2001-01-01")
        assert attrs == {"axis": "T", "standard_name": "time", "long_name": "time"}

    @pytest.mark.parametrize("units", [None, "", "1", "days", "K"])
    def test_steps_without_a_date_are_no_times(self, units):
        """CF has no default for the units of a time, so nothing is claimed (#2128)."""
        assert build_coordinate_attrs("time", units=units) == {"long_name": "time"}

    def test_unknown_dimension_returns_empty(self):
        """Unknown dimension names return an empty dict.

        Test scenario:
            A dimension name like 'ensemble' that is not a standard
            spatial/temporal dimension should return {}.
        """
        attrs = build_coordinate_attrs("ensemble")
        assert attrs == {}, f"Expected empty dict for unknown dim, got {attrs}"

    def test_case_insensitive(self):
        """Dimension name matching is case-insensitive (lowered).

        Test scenario:
            'X', 'Y', 'TIME' should match the same as 'x', 'y', 'time'.
        """
        attrs_upper = build_coordinate_attrs("X", is_geographic=True)
        attrs_lower = build_coordinate_attrs("x", is_geographic=True)
        assert attrs_upper == attrs_lower, (
            f"Case mismatch: upper={attrs_upper}, lower={attrs_lower}"
        )


class TestCreateDimensionCFAttrs:
    """Tests that _create_dimension writes CF attributes to coordinate arrays."""

    def _read_coord_attrs(self, nc, dim_name):
        """Read attributes from a coordinate MDArray by dimension name."""
        rg = nc._raster.GetRootGroup()
        md_arr = rg.OpenMDArray(dim_name)
        if md_arr is None:
            return {}
        result = {}
        for attr in md_arr.GetAttributes():
            result[attr.GetName()] = attr.Read()
        return result

    def test_x_geographic_has_cf_attrs(self):
        """X dimension with geographic CRS has longitude attributes.

        Test scenario:
            from_array with EPSG:4326 should produce x coordinate
            with axis=X, standard_name=longitude, units=degrees_east.
        """
        arr = np.random.default_rng(SEED).random((5, 10)).astype(np.float64)
        nc = NetCDFBase.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=GEO, epsg=4326),
            variable_name="temp",
        )
        attrs = self._read_coord_attrs(nc, "x")
        assert attrs.get("axis") == "X", f"Expected axis=X, got {attrs.get('axis')}"
        assert attrs.get("standard_name") == "longitude", (
            f"Expected standard_name=longitude, got {attrs.get('standard_name')}"
        )
        assert attrs.get("units") == "degrees_east", (
            f"Expected units=degrees_east, got {attrs.get('units')}"
        )

    def test_y_geographic_has_cf_attrs(self):
        """Y dimension with geographic CRS has latitude attributes.

        Test scenario:
            from_array with EPSG:4326 should produce y coordinate
            with axis=Y, standard_name=latitude, units=degrees_north.
        """
        arr = np.random.default_rng(SEED).random((5, 10)).astype(np.float64)
        nc = NetCDFBase.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=GEO, epsg=4326),
            variable_name="temp",
        )
        attrs = self._read_coord_attrs(nc, "y")
        assert attrs.get("axis") == "Y", f"Expected axis=Y, got {attrs.get('axis')}"
        assert attrs.get("standard_name") == "latitude", (
            f"Expected standard_name=latitude, got {attrs.get('standard_name')}"
        )
        assert attrs.get("units") == "degrees_north", (
            f"Expected units=degrees_north, got {attrs.get('units')}"
        )

    def test_x_projected_has_cf_attrs(self):
        """X dimension with projected CRS has projection_x_coordinate.

        Test scenario:
            from_array with EPSG:32637 (UTM) should produce
            x coordinate with units=m and standard_name=projection_x_coordinate.
        """
        geo_utm = (500000.0, 100.0, 0, 3000000.0, 0, -100.0)
        arr = np.random.default_rng(SEED).random((5, 10)).astype(np.float64)
        nc = NetCDFBase.from_array(
            arr=arr,
            geo_ref=GeoReference(geo=geo_utm, epsg=32637),
            variable_name="temp",
        )
        attrs = self._read_coord_attrs(nc, "x")
        assert attrs.get("axis") == "X", f"Expected axis=X, got {attrs.get('axis')}"
        assert attrs.get("standard_name") == "projection_x_coordinate", (
            f"Expected projection_x_coordinate, got {attrs.get('standard_name')}"
        )
        assert attrs.get("units") == "m", f"Expected units=m, got {attrs.get('units')}"

    @staticmethod
    def _series(**dims) -> NetCDFBase:
        """Three steps of a small grid, on the dimensions given."""
        return NetCDFBase.from_array(
            arr=np.random.default_rng(SEED).random((3, 5, 10)),
            geo_ref=GeoReference(geo=GEO),
            variable_name="precip",
            dims=ExtraDimensions(name="time", **dims),
        )

    def test_a_dated_time_dimension_is_a_time_axis(self):
        """Its units say what the numbers are, so `axis` and `standard_name` do as well."""
        attrs = {"time": {"units": "days since 2001-01-01"}}
        nc = self._series(values=[0, 1, 2], attrs=attrs)
        written = self._read_coord_attrs(nc, "time")
        assert (written["axis"], written["standard_name"]) == ("T", "time")

    @pytest.mark.parametrize("dims", [{}, {"values": [3.0, 4.0, 5.0]}])
    def test_an_undated_time_dimension_is_not(self, dims):
        """Steps that nobody dated keep their name only, and are found by it (#2128)."""
        nc = self._series(**dims)
        assert self._read_coord_attrs(nc, "time") == {"long_name": "time"}
        assert nc.isel(time=[1]).get_variable("precip").band_count == 1

    @pytest.mark.parametrize("units", ["days since 2001-01-01", None])
    def test_the_streamed_file_says_the_same(self, tmp_path, units):
        """Written in one step or in two, the time axis has the same attributes."""
        attrs = {"time": {"units": units}} if units else None
        nc = self._series(values=[0, 1, 2], attrs=attrs)
        nc.to_file(tmp_path / "source.nc")
        source = NetCDFBase.read_file(tmp_path / "source.nc")
        source.to_crs(3857, path=tmp_path / "one.nc")
        source.to_crs(3857).to_file(tmp_path / "two.nc")
        one, two = (
            self._read_coord_attrs(NetCDFBase.read_file(tmp_path / name), "time")
            for name in ("one.nc", "two.nc")
        )
        assert one == two
        assert ("axis" in one, "standard_name" in one) == (bool(units), bool(units))

    def test_round_trip_preserves_coord_attrs(self, tmp_path):
        """CF coordinate attributes survive write-to-disk and reload.

        Test scenario:
            Create, write to .nc, read back, verify coordinate
            attributes are preserved.
        """
        arr = np.random.default_rng(SEED).random((5, 10)).astype(np.float64)
        nc = NetCDFBase.from_array(
            arr=arr, geo_ref=GeoReference(geo=GEO), variable_name="temp"
        )
        out_path = str(tmp_path / "coord_attrs.nc")
        nc.to_file(out_path)
        nc2 = NetCDFBase.read_file(out_path)
        rg = nc2._raster.GetRootGroup()
        x_arr = rg.OpenMDArray("x")
        x_attrs = (
            {a.GetName(): a.Read() for a in x_arr.GetAttributes()} if x_arr else {}
        )
        assert x_attrs.get("axis") == "X", (
            f"axis=X lost after round-trip, got {x_attrs.get('axis')}"
        )


class TestAStepThatIsNoTimeIsRead:
    """GDAL remarks on a first dimension that is no time or height; pyramids finds it by name."""

    @pytest.mark.parametrize(
        "names", [["time"], ["member"], ["time", "level"], ["member", "step"]]
    )
    def test_without_a_warning(self, names, tmp_path):
        """Reading a variable from the file says nothing (#2128)."""
        shape = (3,) * len(names) + (5, 10)
        NetCDFBase.from_array(
            arr=np.ones(shape),
            geo_ref=GeoReference(geo=GEO),
            variable_name="precip",
            dims=ExtraDimensions(dims=[(name, None) for name in names]),
        ).to_file(tmp_path / "steps.nc")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            read = NetCDFBase.read_file(tmp_path / "steps.nc").get_variable("precip")
            assert read.read_array().shape == shape
        assert [str(one.message) for one in caught] == []

    def test_other_remarks_are_passed_on(self):
        """Only that one is dropped, and the rest arrive in order."""
        heard = []
        gdal.PushErrorHandler(lambda kind, number, text: heard.append((number, text)))
        try:
            with _without_the_axis_remark():
                gdal.Error(gdal.CE_Warning, 1, "first")
                gdal.Error(
                    gdal.CE_Warning,
                    1,
                    "dimension #0 (time) is not a Time or Vertical dimension.",
                )
                gdal.Error(gdal.CE_Warning, 5, "second")
        finally:
            gdal.PopErrorHandler()
        assert heard == [(1, "first"), (5, "second")]
