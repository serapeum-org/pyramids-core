"""A CRS written as CF grid-mapping parameters reads back as the same CRS (#2028).

Compared with `IsSame`, never by WKT: two spellings of one CRS differ as text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal, osr

from pyramids.base.crs import sr_from_user_input
from pyramids.netcdf import GeoReference, NetCDF
from pyramids.netcdf.cf import (
    _CF_GRID_MAPPINGS,
    grid_mapping_to_srs,
    srs_to_grid_mapping,
)
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.utils import read_cf_attributes

pytestmark = pytest.mark.core

FALSE_ORIGIN = {"false_easting": 5.0, "false_northing": 7.0}
CENTRE = {
    "latitude_of_projection_origin": 40.0,
    "longitude_of_projection_origin": 10.0,
}
CONIC = {
    "latitude_of_projection_origin": 40.0,
    "longitude_of_central_meridian": 10.0,
    "standard_parallel": [30.0, 50.0],
}
SATELLITE = {
    "longitude_of_projection_origin": -75.0,
    "perspective_point_height": 35786023.0,
}
#: One CRS or more for every name the reader knows, as the parameters that describe it.
MAPPINGS = {
    "transverse_mercator": [
        {
            "latitude_of_projection_origin": 40.0,
            "longitude_of_central_meridian": 10.0,
            "scale_factor_at_central_meridian": 0.9996,
        }
    ],
    "lambert_conformal_conic": [CONIC, {**CONIC, "standard_parallel": 40.0}],
    "albers_conical_equal_area": [CONIC],
    "mercator": [
        {"longitude_of_projection_origin": 10.0, "standard_parallel": 20.0},
        {
            "longitude_of_projection_origin": 10.0,
            "scale_factor_at_projection_origin": 0.9,
        },
    ],
    "polar_stereographic": [
        {
            "latitude_of_projection_origin": -90.0,
            "straight_vertical_longitude_from_pole": 10.0,
            "standard_parallel": -71.0,
        },
        {
            "latitude_of_projection_origin": 90.0,
            "straight_vertical_longitude_from_pole": 10.0,
            "scale_factor_at_projection_origin": 0.994,
        },
    ],
    "stereographic": [{**CENTRE, "scale_factor_at_projection_origin": 0.9}],
    "lambert_azimuthal_equal_area": [CENTRE],
    "orthographic": [CENTRE],
    "azimuthal_equidistant": [CENTRE],
    "geostationary": [
        {**SATELLITE, "sweep_angle_axis": "x"},
        {**SATELLITE, "sweep_angle_axis": "y"},
    ],
    "sinusoidal": [{"longitude_of_projection_origin": 10.0}],
    "lambert_cylindrical_equal_area": [
        {"longitude_of_central_meridian": 10.0, "standard_parallel": 30.0}
    ],
    "vertical_perspective": [{**CENTRE, "perspective_point_height": 5000000.0}],
}
CASES = [
    pytest.param(name, {**params, **offset}, id=f"{name}-{index}-{label}")
    for name, variants in MAPPINGS.items()
    for index, params in enumerate(variants)
    for label, offset in (("plain", {}), ("offset", FALSE_ORIGIN))
]


def _without_wkt(srs: osr.SpatialReference) -> tuple[str, dict]:
    """The mapping `srs` is written as, less the `crs_wkt` a reader would take instead."""
    name, params = srs_to_grid_mapping(srs)
    del params["crs_wkt"]
    return name, params


def _is_same(srs: osr.SpatialReference, source: osr.SpatialReference) -> bool:
    """`IsSame`, against `source` or against `source` read back from its own WKT.

    GDAL keeps an x sweep in a WKT extension, and `IsSame` tells a CRS that has one from the same
    CRS without it.
    """
    reread = sr_from_user_input(source.ExportToWkt())
    return bool(srs.IsSame(source) or srs.IsSame(reread))


def test_every_readable_name_has_a_case():
    """A name added to the table needs a CRS here."""
    assert set(MAPPINGS) == set(_CF_GRID_MAPPINGS)


@pytest.mark.parametrize("name, params", CASES)
def test_with_the_wkt(name: str, params: dict):
    """The WKT travels with the parameters, so any CRS survives."""
    source = grid_mapping_to_srs(name, params)
    assert _is_same(grid_mapping_to_srs(*srs_to_grid_mapping(source)), source)


@pytest.mark.parametrize("name, params", CASES)
def test_from_the_parameters_alone(name: str, params: dict):
    """The parameters describe the CRS on their own, under the name they were read from."""
    source = grid_mapping_to_srs(name, params)
    written_name, written = _without_wkt(source)
    assert written_name == name
    assert _is_same(grid_mapping_to_srs(written_name, written), source)


def test_a_geographic_crs():
    """`latitude_longitude` has an ellipsoid and no projection."""
    source = grid_mapping_to_srs("latitude_longitude", {})
    name, params = _without_wkt(source)
    assert name == "latitude_longitude"
    assert set(params) == {"semi_major_axis", "inverse_flattening"}
    assert _is_same(grid_mapping_to_srs(name, params), source)


def test_a_projection_cf_does_not_name():
    """Robinson has no CF name: only its WKT describes it, and reading by name says so."""
    source = sr_from_user_input("+proj=robin")
    name, params = srs_to_grid_mapping(source)
    assert _is_same(grid_mapping_to_srs(name, params), source)
    with pytest.raises(ValueError, match="crs_wkt"):
        grid_mapping_to_srs("robinson", {})


@pytest.mark.parametrize(
    "name, expected",
    [
        ("sinusoidal", {"longitude_of_projection_origin": 10.0}),
        (
            "lambert_cylindrical_equal_area",
            {"longitude_of_central_meridian": 10.0, "standard_parallel": 30.0},
        ),
        ("vertical_perspective", {**CENTRE, "perspective_point_height": 5000000.0}),
        (
            "mercator",
            {"longitude_of_projection_origin": 10.0, "standard_parallel": 20.0},
        ),
    ],
)
def test_nothing_the_crs_does_not_set_is_written(name: str, expected: dict):
    """The table's defaults fill in for a file; they are not facts about a CRS."""
    _, params = _without_wkt(grid_mapping_to_srs(name, MAPPINGS[name][0]))
    ellipsoid = {"semi_major_axis": 6378137.0, "inverse_flattening": 298.257223563}
    assert params == {**ellipsoid, **expected}


class TestTheNamesTheWriterDidNotKnow:
    """These were written as `latitude_longitude`, which calls a grid in metres geographic."""

    @pytest.mark.parametrize("name", ["sinusoidal", "lambert_cylindrical_equal_area"])
    def test_a_grid_file(self, name: str, tmp_path: Path):
        """The mapping is named in the file and the CRS reads back.

        Not for a vertical perspective CRS: GDAL 3.13.3 crashes when it saves a grid in one.
        """
        source = grid_mapping_to_srs(name, MAPPINGS[name][0])
        path = str(tmp_path / "grid.nc")
        NetCDF.from_array(
            np.ones((3, 3)),
            geo_ref=GeoReference(
                geo=(0.0, 1000.0, 0.0, 0.0, 0.0, -1000.0), epsg=source.ExportToWkt()
            ),
            variable_name="t",
        ).to_file(path)
        back = NetCDF.read_file(path)
        mapping = back._raster.GetRootGroup().OpenMDArray("spatial_ref")
        assert mapping.GetAttribute("grid_mapping_name").ReadAsString() == name
        assert _is_same(sr_from_user_input(back.get_variable("t").crs), source)

    @pytest.mark.parametrize(
        "name", ["sinusoidal", "lambert_cylindrical_equal_area", "vertical_perspective"]
    )
    def test_a_mesh_file(self, name: str, tmp_path: Path):
        """A mesh names the mapping too, and its parameters alone give the CRS back."""
        source = grid_mapping_to_srs(name, MAPPINGS[name][0])
        path = str(tmp_path / "mesh.nc")
        topology = MeshDataset.from_arrays(
            node_x=np.array([0.0, 1000.0, 0.0]),
            node_y=np.array([0.0, 0.0, 1000.0]),
            face_node_connectivity=np.array([[0, 1, 2]]),
        ).mesh
        MeshDataset(
            mesh=topology,
            data_variables={},
            global_attributes={},
            crs_wkt=source.ExportToWkt(),
        ).io.to_file(path)
        store = gdal.OpenEx(path, gdal.OF_MULTIDIM_RASTER)
        attrs = read_cf_attributes(store.GetRootGroup().OpenMDArray("crs"))
        assert attrs["grid_mapping_name"] == name
        assert attrs.pop("crs_wkt")
        assert _is_same(grid_mapping_to_srs(name, attrs), source)
        assert _is_same(sr_from_user_input(MeshDataset.read_file(path).crs_wkt), source)
