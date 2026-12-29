"""A mesh is read with the CRS its file declares by an EPSG code (#2119).

`ugrid.nc` is a D-Flow FM file. It has the code 28992 beside a `grid_mapping_name` that names no
projection, and no `crs_wkt`.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from osgeo import gdal
from pyproj import CRS
from shapely.geometry import box

from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

PATH = Path(__file__).parents[2] / "data" / "netcdf" / "ugrid" / "ugrid.nc"


@pytest.fixture(scope="module")
def mesh() -> MeshDataset:
    """The D-Flow FM mesh; no test changes it."""
    return MeshDataset.read_file(PATH)


@pytest.fixture(scope="module")
def western_half(mesh) -> gpd.GeoDataFrame:
    """The western half of the mesh, in the CRS of the mesh."""
    west, south, east, north = mesh.mesh.bounds
    half = box(west, south, (west + east) / 2, north)
    return gpd.GeoDataFrame(geometry=[half], crs=28992)


def test_every_reader_gives_the_crs(mesh):
    """The mesh and its exported box have it, however the file is read."""
    (from_all,) = MeshDataset.read_all(PATH).values()
    codes = {mesh.epsg, from_all.epsg, mesh.mesh.crs.to_epsg()}
    assert codes == {28992}
    assert mesh.bounds.crs == mesh.crs


@pytest.mark.parametrize("epsg", [28992, 4326])
def test_a_mask_in_any_crs_selects_the_same_faces(mesh, western_half, epsg):
    """The mask in degrees used to be compared with metres, and selected nothing."""
    assert mesh.spatial.crop(western_half.to_crs(epsg)).n_face == 3312


def test_the_mesh_can_be_reprojected(mesh):
    """`to_crs` refused, because it did not know the CRS to start from."""
    west, south, east, north = mesh.spatial.to_crs(4326).mesh.bounds
    assert 3 < west < east < 5
    assert 51 < south < north < 52


def test_the_crs_is_written_back(mesh, tmp_path):
    """The file that pyramids writes declares it as a WKT."""
    mesh.io.to_file(tmp_path / "copy.nc")
    assert MeshDataset.read_file(tmp_path / "copy.nc").epsg == 28992


def test_a_wkt_beside_the_code_decides(mesh, tmp_path):
    """The code is the last resort: a file that has a WKT keeps the CRS of the WKT."""
    path = tmp_path / "both.nc"
    mesh.io.to_file(path)
    store = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    crs = store.GetRootGroup().OpenMDArray("crs")
    code = crs.CreateAttribute("epsg", [], gdal.ExtendedDataType.Create(gdal.GDT_Int32))
    code.Write(32631)
    del crs, code
    store.Close()
    assert MeshDataset.read_file(path).epsg == 28992


def test_the_crs_the_nodes_name_decides(mesh, tmp_path):
    """The `grid_mapping` of the node coordinates can name any variable, and goes before `crs`."""
    path = tmp_path / "named.nc"
    mesh.io.to_file(path)
    store = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER | gdal.OF_UPDATE)
    rg = store.GetRootGroup()
    text = gdal.ExtendedDataType.CreateString()
    utm = rg.CreateMDArray("utm", [], gdal.ExtendedDataType.Create(gdal.GDT_Int32))
    wkt = utm.CreateAttribute("crs_wkt", [], text)
    wkt.Write(CRS.from_epsg(32631).to_wkt("WKT1_GDAL"))
    nodes = rg.OpenMDArray("mesh2d_node_x")
    name = nodes.CreateAttribute("grid_mapping", [], text)
    name.Write("utm")
    del utm, wkt, nodes, name, rg
    store.Close()
    assert MeshDataset.read_file(path).epsg == 32631
