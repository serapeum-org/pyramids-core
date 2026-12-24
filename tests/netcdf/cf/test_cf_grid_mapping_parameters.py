"""A CRS built from CF grid-mapping parameters alone, without `crs_wkt` (#1964)."""

from __future__ import annotations

import pytest

from pyramids.netcdf.cf import grid_mapping_to_srs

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
