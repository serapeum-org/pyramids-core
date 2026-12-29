"""A CRS built from CF grid-mapping parameters alone, without `crs_wkt` (#1964)."""

from __future__ import annotations

import pytest

from pyramids.base.crs import sr_from_user_input
from pyramids.netcdf.cf import grid_mapping_to_srs, srs_to_grid_mapping
from pyramids.netcdf.ugrid.io import _crs_wkt_from_grid_mapping_attrs

pytestmark = pytest.mark.core

FALSE_ORIGIN = {"false_easting": 1.0, "false_northing": 2.0}
CENTRE = {
    "latitude_of_projection_origin": 40.0,
    "longitude_of_projection_origin": 10.0,
}
TAIL = "+x_0=1 +y_0=2 +ellps=WGS84 +units=m +no_defs"


@pytest.mark.parametrize(
    "name, params, expected",
    [
        (
            "transverse_mercator",
            {
                "latitude_of_projection_origin": 40.0,
                "longitude_of_central_meridian": 10.0,
                "scale_factor_at_central_meridian": 0.9996,
            },
            "+proj=tmerc +lat_0=40 +lon_0=10 +k=0.9996",
        ),
        (
            "lambert_conformal_conic",
            {
                "standard_parallel": [30.0, 60.0],
                "latitude_of_projection_origin": 40.0,
                "longitude_of_central_meridian": 10.0,
            },
            "+proj=lcc +lat_0=40 +lon_0=10 +lat_1=30 +lat_2=60",
        ),
        (
            "lambert_conformal_conic",
            {
                "standard_parallel": 40.0,
                "latitude_of_projection_origin": 40.0,
                "longitude_of_central_meridian": 10.0,
            },
            "+proj=lcc +lat_0=40 +lon_0=10 +lat_1=40 +lat_2=40",
        ),
        (
            "albers_conical_equal_area",
            {
                "standard_parallel": [30.0, 60.0],
                "latitude_of_projection_origin": 40.0,
                "longitude_of_central_meridian": 10.0,
            },
            "+proj=aea +lat_0=40 +lon_0=10 +lat_1=30 +lat_2=60",
        ),
        (
            "mercator",
            {"longitude_of_projection_origin": 10.0, "standard_parallel": 20.0},
            "+proj=merc +lat_ts=20 +lon_0=10",
        ),
        (
            "mercator",
            {
                "longitude_of_projection_origin": 10.0,
                "scale_factor_at_projection_origin": 0.9,
            },
            "+proj=merc +lon_0=10 +k=0.9",
        ),
        (
            "polar_stereographic",
            {
                "latitude_of_projection_origin": 90.0,
                "straight_vertical_longitude_from_pole": -45.0,
                "scale_factor_at_projection_origin": 0.994,
            },
            "+proj=stere +lat_0=90 +lon_0=-45 +k=0.994",
        ),
        (
            "stereographic",
            {**CENTRE, "scale_factor_at_projection_origin": 0.9},
            "+proj=stere +lat_0=40 +lon_0=10 +k=0.9",
        ),
        (
            "lambert_azimuthal_equal_area",
            CENTRE,
            "+proj=laea +lat_0=40 +lon_0=10",
        ),
        ("orthographic", CENTRE, "+proj=ortho +lat_0=40 +lon_0=10"),
        ("azimuthal_equidistant", CENTRE, "+proj=aeqd +lat_0=40 +lon_0=10"),
        (
            "geostationary",
            {
                "longitude_of_projection_origin": -75.0,
                "perspective_point_height": 35786023.0,
            },
            "+proj=geos +lon_0=-75 +h=35786023",
        ),
        (
            "sinusoidal",
            {"longitude_of_projection_origin": 10.0},
            "+proj=sinu +lon_0=10",
        ),
        (
            "lambert_cylindrical_equal_area",
            {"longitude_of_central_meridian": 10.0, "standard_parallel": 30.0},
            "+proj=cea +lat_ts=30 +lon_0=10",
        ),
        (
            "vertical_perspective",
            {**CENTRE, "perspective_point_height": 5000000.0},
            "+proj=nsper +lat_0=40 +lon_0=10 +h=5000000",
        ),
    ],
)
def test_each_projection_takes_its_own_parameters(
    name: str, params: dict, expected: str
):
    """Every supported name puts each parameter in its own place."""
    srs = grid_mapping_to_srs(name, {**params, **FALSE_ORIGIN})
    assert srs.ExportToProj4() == f"{expected} {TAIL}"


def test_a_geographic_mapping_has_no_projection():
    """`latitude_longitude` sets the ellipsoid and nothing else."""
    srs = grid_mapping_to_srs("latitude_longitude", {"earth_radius": 6371229.0})
    assert srs.ExportToProj4() == "+proj=longlat +R=6371229 +no_defs"


@pytest.mark.parametrize("name", ["rotated_latitude_longitude", "oblique_mercator"])
def test_an_unsupported_name_is_refused(name: str):
    """A name that cannot be built is an error that asks for `crs_wkt`."""
    with pytest.raises(ValueError, match="crs_wkt"):
        grid_mapping_to_srs(name, {})


def test_a_scale_factor_the_projection_cannot_take_is_refused():
    """A cylindrical equal-area CRS is built from its parallel, so a scale factor alone is an error."""
    with pytest.raises(ValueError, match="standard_parallel"):
        grid_mapping_to_srs(
            "lambert_cylindrical_equal_area", {"scale_factor_at_projection_origin": 0.9}
        )


class TestPolarStereographic:
    """The latitude of true scale comes from `standard_parallel`."""

    @pytest.mark.parametrize(
        "params, expected",
        [
            pytest.param(
                {"latitude_of_projection_origin": 90.0, "standard_parallel": 70.0},
                "+lat_0=90 +lat_ts=70",
                id="north",
            ),
            pytest.param(
                {"latitude_of_projection_origin": -90.0, "standard_parallel": -71.0},
                "+lat_0=-90 +lat_ts=-71",
                id="south",
            ),
            pytest.param(
                {"latitude_of_projection_origin": -90.0, "standard_parallel": 71.0},
                "+lat_0=-90 +lat_ts=-71",
                id="south, parallel without its sign",
            ),
            pytest.param(
                {"standard_parallel": -71.0},
                "+lat_0=-90 +lat_ts=-71",
                id="south, no origin given",
            ),
            pytest.param(
                {"latitude_of_projection_origin": 90.0, "standard_parallel": [70.0]},
                "+lat_0=90 +lat_ts=70",
                id="one-element list",
            ),
            pytest.param(
                {"latitude_of_projection_origin": 70.0},
                "+lat_0=90 +lat_ts=70",
                id="as earlier releases wrote it",
            ),
            pytest.param({}, "+lat_0=90 +lon_0=0 +k=1", id="nothing given"),
        ],
    )
    def test_the_true_scale_latitude(self, params: dict, expected: str):
        """Each spelling gives the same pole and latitude of true scale."""
        srs = grid_mapping_to_srs("polar_stereographic", params)
        assert srs.ExportToProj4().startswith(f"+proj=stere {expected} ")

    def test_the_writer_names_the_pole_and_the_parallel(self):
        """EPSG:3413 is centred on the pole and true to scale at 70 degrees."""
        _, params = srs_to_grid_mapping(sr_from_user_input(3413))
        assert params["latitude_of_projection_origin"] == 90.0
        assert params["standard_parallel"] == 70.0


class TestGeostationary:
    """The sweep axis is read and written."""

    @pytest.mark.parametrize(
        "axis, sweeps_x",
        [
            ({"sweep_angle_axis": "x"}, True),
            ({"fixed_angle_axis": "y"}, True),
            ({"sweep_angle_axis": "y"}, False),
            ({"fixed_angle_axis": "x"}, False),
            ({}, False),
        ],
    )
    def test_the_axis_is_read(self, axis: dict, sweeps_x: bool):
        """`sweep_angle_axis` and its complement `fixed_angle_axis` both count."""
        srs = grid_mapping_to_srs(
            "geostationary",
            {
                "longitude_of_projection_origin": -75.0,
                "perspective_point_height": 35786023.0,
                **axis,
            },
        )
        assert ("+sweep=x" in srs.ExportToProj4()) is sweeps_x

    @pytest.mark.parametrize("axis", ["x", "y"])
    def test_the_writer_names_the_axis_the_crs_has(self, axis: str):
        """The axis comes from the CRS."""
        srs = sr_from_user_input(f"+proj=geos +h=35786023 +lon_0=-75 +sweep={axis}")
        assert srs_to_grid_mapping(srs)[1]["sweep_angle_axis"] == axis


@pytest.mark.parametrize(
    "crs",
    [
        3413,
        3031,
        32661,
        "+proj=geos +h=35786023 +lon_0=-75 +sweep=x",
        "+proj=geos +h=35786023 +lon_0=-75 +sweep=y",
    ],
)
def test_a_mesh_without_a_wkt_gets_the_crs_that_was_written(crs: int | str):
    """The mesh reader rebuilds the written CRS from its parameters."""
    source = sr_from_user_input(crs)
    name, params = srs_to_grid_mapping(source)
    del params["crs_wkt"]
    _, wkt = _crs_wkt_from_grid_mapping_attrs({"grid_mapping_name": name, **params})
    expected = source.ExportToProj4().replace("+datum=WGS84", "+ellps=WGS84")
    assert sr_from_user_input(wkt).ExportToProj4() == expected


@pytest.mark.parametrize("code", [28992, "28992", 28992.0])
def test_a_code_stands_in_for_a_name_that_is_no_projection(code):
    """D-Flow FM gives a projected CRS by its code, beside the name "Unknown projected" (#2119)."""
    matched, wkt = _crs_wkt_from_grid_mapping_attrs(
        {"grid_mapping_name": "Unknown projected", "epsg": code}
    )
    assert matched
    assert sr_from_user_input(wkt).GetAuthorityCode(None) == "28992"


@pytest.mark.parametrize("attrs", [{}, {"epsg": 0}, {"epsg": -5}, {"epsg": "none"}])
def test_a_name_without_a_usable_code_is_no_crs(attrs):
    """The search still ends at this variable, because it is about a CRS."""
    attrs = {"grid_mapping_name": "Unknown projected", **attrs}
    assert _crs_wkt_from_grid_mapping_attrs(attrs) == (True, None)


def test_a_projection_goes_before_the_code():
    """The parameters say exactly what the CRS is, so a code beside them is not needed."""
    attrs = {"grid_mapping_name": "latitude_longitude", "epsg": 28992}
    _, wkt = _crs_wkt_from_grid_mapping_attrs(attrs)
    assert sr_from_user_input(wkt).IsGeographic()
