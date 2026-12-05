"""#1743: surface the vertical (sigma / z-level) layer coordinate when reading a 3-D UGRID map.

A 3-D D-Flow FM map already reads with its layer *axis* modelled -- ``n_layer`` is populated and
``selection.isel_layer`` indexes each variable on its own layer axis -- but the vertical coordinate
itself (``mesh2d_layer_sigma``, an ``ocean_sigma_coordinate``) was dropped, so a caller knew a
variable had four layers but not what depths they were. The uniform-layer model had nowhere to hold
them: ``layer_z`` lives only inside the ragged ``VolumeTopology``, which does not apply to a uniform
FM map. ``MeshDataset.layer_coordinate`` is that home.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal
from pyproj import CRS

from pyramids.netcdf.cf import write_attributes_to_md_array, write_global_attributes
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.io import write_ugrid_topology
from tests.netcdf.ugrid.conftest import two_triangle_mesh

pytestmark = pytest.mark.core

_SIGMA = np.array([-0.875, -0.625, -0.375, -0.125])


def _write_fm_map(
    path,
    *,
    layered: bool = True,
    standard_name: str = "ocean_sigma_coordinate",
    units: str = "1",
    coordinate_values: np.ndarray | None = None,
) -> None:
    """Write a synthetic D-Flow FM map: a 2-face surface, optionally with a layer axis.

    Args:
        path: Output ``.nc`` path.
        layered: Write the ``nmesh2d_layer`` dimension, its vertical coordinate and a layered
            ``(time, layer, face)`` result. ``False`` writes a plain 2-D map.
        standard_name: ``standard_name`` of the vertical coordinate variable.
        units: ``units`` of the vertical coordinate variable.
        coordinate_values: The coordinate values; defaults to four sigma levels.
    """
    mesh = two_triangle_mesh()
    values = _SIGMA if coordinate_values is None else coordinate_values
    drv = gdal.GetDriverByName("netCDF")
    ds = drv.CreateMultiDimensional(str(path))
    rg = ds.GetRootGroup()
    dims = write_ugrid_topology(rg, mesh, "mesh2d", CRS.from_epsg(28992).to_wkt())
    face_dim = dims["mesh2d_nFaces"]
    n_time = 3
    time_dim = rg.CreateDimension("time", None, None, n_time)
    handles = []

    time_arr = rg.CreateMDArray(
        "time", [time_dim], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    )
    time_arr.Write(np.arange(n_time, dtype=np.float64))
    write_attributes_to_md_array(
        time_arr,
        {"standard_name": "time", "units": "seconds since 2020-01-01 00:00:00"},
    )
    handles.append(time_arr)

    if layered:
        layer_dim = rg.CreateDimension("nmesh2d_layer", None, None, int(values.size))
        coord = rg.CreateMDArray(
            "mesh2d_layer_sigma",
            [layer_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        coord.Write(np.ascontiguousarray(values, dtype=np.float64))
        write_attributes_to_md_array(
            coord,
            {
                "standard_name": standard_name,
                "long_name": "layer coordinate",
                "units": units,
                "positive": "up",
            },
        )
        sa1 = rg.CreateMDArray(
            "mesh2d_sa1",
            [time_dim, layer_dim, face_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        sa1.Write(
            np.arange(n_time * values.size * mesh.n_face, dtype=np.float64).reshape(
                n_time, int(values.size), mesh.n_face
            )
        )
        write_attributes_to_md_array(
            sa1,
            {
                "mesh": "mesh2d",
                "location": "face",
                "standard_name": "sea_water_salinity",
            },
        )
        handles += [coord, sa1, layer_dim]

    s1 = rg.CreateMDArray(
        "mesh2d_s1",
        [time_dim, face_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Float64),
    )
    s1.Write(np.zeros((n_time, mesh.n_face)))
    write_attributes_to_md_array(
        s1,
        {"mesh": "mesh2d", "location": "face", "standard_name": "sea_surface_height"},
    )
    handles.append(s1)

    write_global_attributes(
        rg, {"Conventions": "CF-1.8 UGRID-1.0", "institution": "Deltares"}
    )
    # Release every GDAL handle so the netCDF is flushed and closed before it is read back.
    handles.clear()
    del dims, face_dim, time_dim, rg
    ds = None  # noqa: F841


class TestLayerCoordinateRead:
    """Reading the vertical coordinate off a 3-D UGRID map (#1743)."""

    def test_sigma_coordinate_is_surfaced(self, tmp_path):
        """A ``ocean_sigma_coordinate`` sized to the layer dimension is read onto the dataset."""
        out = tmp_path / "fm3d.nc"
        _write_fm_map(out)
        coord = MeshDataset.read_file(out).layer_coordinate
        assert coord is not None, "the layer coordinate must be read, not dropped"
        np.testing.assert_allclose(coord.values, _SIGMA)

    def test_coordinate_carries_its_cf_metadata(self, tmp_path):
        """The coordinate keeps the metadata needed to interpret it, plus its source name."""
        out = tmp_path / "fm3d.nc"
        _write_fm_map(out)
        coord = MeshDataset.read_file(out).layer_coordinate
        assert coord.standard_name == "ocean_sigma_coordinate", coord
        assert coord.units == "1", coord
        assert coord.positive == "up", coord
        assert coord.name == "mesh2d_layer_sigma", coord

    def test_n_layer_matches_the_coordinate_length(self, tmp_path):
        """The coordinate has one value per layer centre."""
        out = tmp_path / "fm3d.nc"
        _write_fm_map(out)
        md = MeshDataset.read_file(out)
        assert md.layer_coordinate.n_layer == md.n_layer == 4, md.layer_coordinate

    def test_zlevel_coordinate_is_surfaced(self, tmp_path):
        """An ``ocean_zlevel_coordinate`` is recognised as well as the sigma form."""
        out = tmp_path / "fm3d_z.nc"
        _write_fm_map(
            out,
            standard_name="ocean_zlevel_coordinate",
            units="m",
            coordinate_values=np.array([-30.0, -20.0, -10.0, -2.5]),
        )
        coord = MeshDataset.read_file(out).layer_coordinate
        assert coord.standard_name == "ocean_zlevel_coordinate", coord
        assert coord.units == "m", coord
        np.testing.assert_allclose(coord.values, np.array([-30.0, -20.0, -10.0, -2.5]))

    def test_two_dimensional_map_has_no_layer_coordinate(self, tmp_path):
        """A 2-D map carries no vertical coordinate, so the attribute answers ``None``."""
        out = tmp_path / "fm2d.nc"
        _write_fm_map(out, layered=False)
        md = MeshDataset.read_file(out)
        assert md.layer_coordinate is None, md.layer_coordinate
        assert md.n_layer is None, md.n_layer


class TestUniformLayerContractUnchanged:
    """The uniform-layer contract #1743 was originally misdiagnosed against (regression guard)."""

    def test_volume_topology_stays_none_for_a_uniform_layer_map(self, tmp_path):
        """A uniform-layer map models the layer densely: no ragged volume topology is invented."""
        out = tmp_path / "fm3d.nc"
        _write_fm_map(out)
        md = MeshDataset.read_file(out)
        assert md.volume_topology is None, md.volume_topology
        assert md.n_volume is None, md.n_volume

    def test_layer_axis_is_still_modelled(self, tmp_path):
        """``n_layer`` and layer-aware selection keep working alongside the new coordinate."""
        out = tmp_path / "fm3d.nc"
        _write_fm_map(out)
        md = MeshDataset.read_file(out)
        assert md.n_layer == 4, md.n_layer
        assert md.data_vars["mesh2d_sa1"].data.shape == (3, 4, 2)
        assert md.selection.isel_layer(1).data_vars["mesh2d_sa1"].data.shape == (3, 2)
