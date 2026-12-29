"""Every `GeoDataFrame` a mesh exports carries the CRS of the mesh (#2113)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyproj import CRS
from shapely.geometry import Point

from pyramids.base.crs import crs_spec, sr_from_epsg
from pyramids.netcdf.ugrid import Mesh1d, Mesh1d2d, Mesh2d, MeshDataset, Network
from pyramids.netcdf.ugrid.connectivity import Connectivity

pytestmark = pytest.mark.core

X = np.array([0.0, 1.0, 1.0, 0.0])
Y = np.array([0.0, 0.0, 1.0, 1.0])

CUSTOM = "+proj=tmerc +lat_0=10 +lon_0=20 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m"
#: The text ESRI writes for a CRS names no axes. They are read as east and north, where EPSG has
#: north first.
ESRI = CRS.from_epsg(20016).to_wkt("WKT1_ESRI")

WKTS = {
    "code": CRS.from_epsg(28992).to_wkt(),
    "gdal-wkt": sr_from_epsg(28992).ExportToWkt(),
    "wkt-only": CRS.from_proj4(CUSTOM).to_wkt(),
    "esri-wkt": ESRI,
}


def _surface(crs) -> Mesh2d:
    """The unit square as two triangles."""
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    table = Connectivity(faces, -1, "face_node_connectivity", 0)
    return Mesh2d(X, Y, table, crs=crs)


def _exports(wkt) -> dict[str, gpd.GeoDataFrame]:
    """The frames of the four classes that stamp one, for the same CRS."""
    crs = None if wkt is None else CRS.from_wkt(wkt)
    river = Mesh1d(X, Y, np.array([[0, 1], [1, 2], [2, 3]]), crs=crs)
    surface = _surface(crs)
    contacts = Mesh1d2d(river, surface, np.array([0]), np.array([1]), crs=crs)
    return {
        "Network": Network(["Rhine"], X, Y, np.array([4]), crs=crs).to_geodataframe(),
        "Mesh1d": river.to_geodataframe(),
        "Mesh1d2d": contacts.to_geodataframe(),
        "MeshDataset": MeshDataset(surface, {}, {}, crs_wkt=wkt).bounds,
    }


@pytest.mark.parametrize("wkt", WKTS.values(), ids=WKTS)
def test_the_four_exports_carry_the_crs_of_the_mesh(wkt):
    """The same mesh gives the same CRS, whichever class exports the frame."""
    crs = CRS.from_wkt(wkt)
    assert {name: frame.crs == crs for name, frame in _exports(wkt).items()} == {
        "Network": True,
        "Mesh1d": True,
        "Mesh1d2d": True,
        "MeshDataset": True,
    }


def test_a_mesh_without_a_crs_exports_none():
    """No frame gets a CRS that the mesh does not have."""
    assert [frame.crs for frame in _exports(None).values()] == [None] * 4


@pytest.mark.parametrize(
    "name, agree",
    [("code", True), ("gdal-wkt", True), ("wkt-only", True), ("esri-wkt", False)],
)
def test_the_crs_and_its_code_can_disagree(name, agree):
    """`crs_spec` answers a code, and the code can name another axis order than the mesh has.

    This is why a mesh stamps its `crs`, and not the code of it.
    """
    mesh = MeshDataset(_surface(None), {}, {}, crs_wkt=WKTS[name])
    by_code = CRS.from_user_input(crs_spec(mesh.epsg, mesh.crs_wkt))
    assert (mesh.crs == by_code) is agree


def test_the_box_of_a_mesh_goes_with_its_faces():
    """geopandas refuses to put frames of two CRSs together."""
    mesh = MeshDataset(_surface(None), {}, {}, crs_wkt=ESRI)
    together = pd.concat([mesh.bounds, mesh.vector.to_geodataframe()])
    assert (len(together), together.crs) == (3, mesh.crs)


@pytest.mark.parametrize("wkt", WKTS.values(), ids=WKTS)
def test_the_stations_of_a_series_carry_the_crs_of_the_mesh(wkt):
    """Stations that declare no CRS are read in the coordinates of the mesh, so they get its CRS."""
    mesh = MeshDataset(_surface(None), {}, {}, crs_wkt=wkt)
    mesh = mesh.variables.with_variable("level", np.array([[1.0, 2.0], [3.0, 4.0]]))
    gauge = gpd.GeoDataFrame(geometry=[Point(0.7, 0.2)])
    series = mesh.analysis.extract_series(gauge, variable_name="level")
    assert series.stations.crs == mesh.crs
    assert CRS.from_wkt(series.crs_wkt) == mesh.crs
    assert series.epsg == mesh.epsg
