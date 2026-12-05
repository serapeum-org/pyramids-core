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
from pyramids.netcdf.ugrid.io import parse_layer_coordinate, write_ugrid_topology
from pyramids.netcdf.ugrid.models import (
    LAYER_COORDINATE_STANDARD_NAMES,
    LayerCoordinate,
    MeshVariable,
    VolumeTopology,
)
from tests.netcdf.ugrid.conftest import two_triangle_mesh

pytestmark = pytest.mark.core

_SIGMA = np.array([-0.875, -0.625, -0.375, -0.125])


def _write_fm_map(
    path,
    *,
    layered: bool = True,
    standard_name: str = "ocean_sigma_coordinate",
    units: str | None = "1",
    positive: object = "up",
    coordinate_values: np.ndarray | None = None,
    interface_values: np.ndarray | None = None,
) -> None:
    """Write a synthetic D-Flow FM map: a 2-face surface, optionally with a layer axis.

    Args:
        path: Output ``.nc`` path.
        layered: Write the ``nmesh2d_layer`` dimension, its vertical coordinate and a layered
            ``(time, layer, face)`` result. ``False`` writes a plain 2-D map.
        standard_name: ``standard_name`` of the vertical coordinate variable.
        units: ``units`` of the vertical coordinate variable, or ``None`` to declare none.
        positive: ``positive`` attribute of the vertical coordinate variable. Not typed as
            ``str`` so a malformed numeric value can be written.
        coordinate_values: The coordinate values; defaults to four sigma levels.
        interface_values: Layer *interface* coordinates to write alongside the centres, under
            the same ``standard_name`` -- what a real 3-D FM map does. ``None`` writes none.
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
        coord_attrs = {
            "standard_name": standard_name,
            "long_name": "layer coordinate",
            "positive": positive,
        }
        if units is not None:
            coord_attrs["units"] = units
        write_attributes_to_md_array(coord, coord_attrs)
        if interface_values is not None:
            iface_dim = rg.CreateDimension(
                "nmesh2d_interface", None, None, int(interface_values.size)
            )
            iface = rg.CreateMDArray(
                "mesh2d_interface_sigma",
                [iface_dim],
                gdal.ExtendedDataType.Create(gdal.GDT_Float64),
            )
            iface.Write(np.ascontiguousarray(interface_values, dtype=np.float64))
            write_attributes_to_md_array(
                iface,
                {
                    "standard_name": standard_name,
                    "long_name": "layer interface coordinate",
                    "units": "1",
                    "positive": "up",
                },
            )
            handles += [iface, iface_dim]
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


def _mem_layer_group(
    values: np.ndarray, attrs: dict, *, extra_2d: bool = False
) -> tuple[gdal.Dataset, gdal.Group]:
    """Build an in-memory multidimensional group holding one candidate coordinate.

    GDAL's ``MEM`` driver has no CF semantics, so it keeps ``units`` as a plain attribute and
    leaves :meth:`MDArray.GetUnit` empty -- the driver shape
    :func:`~pyramids.netcdf.ugrid.io.parse_layer_coordinate` falls back for, which the netCDF
    driver cannot reproduce because it promotes ``units`` to the first-class unit.

    Args:
        values: The 1-D coordinate values.
        attrs: Attributes to write onto the coordinate array.
        extra_2d: Also write a two-dimensional array carrying the same ``standard_name``.

    Returns:
        tuple: The dataset (held so the group stays alive) and its root group.
    """
    ds = gdal.GetDriverByName("MEM").CreateMultiDimensional("layer_candidates")
    rg = ds.GetRootGroup()
    layer_dim = rg.CreateDimension("layer", None, None, int(values.size))
    coord = rg.CreateMDArray(
        "sigma", [layer_dim], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    )
    coord.Write(np.ascontiguousarray(values, dtype=np.float64))
    write_attributes_to_md_array(coord, attrs)
    if extra_2d:
        face_dim = rg.CreateDimension("face", None, None, 2)
        block = rg.CreateMDArray(
            "sigma_block",
            [layer_dim, face_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        block.Write(np.zeros((int(values.size), 2)))
        write_attributes_to_md_array(block, dict(attrs))
    return ds, rg


class TestLayerCoordinateCandidateSelection:
    """Which array `parse_layer_coordinate` picks, and how it reads its metadata (#1743)."""

    def test_layer_centres_win_over_the_interfaces(self, tmp_path):
        """With centres and interfaces under one ``standard_name``, the shortest wins."""
        out = tmp_path / "fm3d_iface.nc"
        _write_fm_map(out, interface_values=np.array([-1.0, -0.75, -0.5, -0.25, 0.0]))
        md = MeshDataset.read_file(out)
        coord = md.layer_coordinate
        assert coord.name == "mesh2d_layer_sigma", (
            f"the layer centres must win over the n+1 interfaces, got {coord.name!r}"
        )
        assert coord.n_layer == md.n_layer == 4, coord
        np.testing.assert_allclose(coord.values, _SIGMA)

    def test_a_two_dimensional_candidate_is_skipped(self):
        """An array claiming the ``standard_name`` but not 1-D is not a layer coordinate."""
        attrs = {"standard_name": "ocean_sigma_coordinate", "units": "1"}
        ds, rg = _mem_layer_group(_SIGMA, attrs, extra_2d=True)
        coord = parse_layer_coordinate(rg, "mesh2d")
        assert coord.name == "sigma", (
            f"the 2-D array must be skipped, got {coord.name!r}"
        )
        assert coord.n_layer == 4, coord
        del rg, ds

    def test_units_fall_back_to_the_attribute_when_the_unit_is_unset(self):
        """A driver that leaves ``GetUnit`` empty still yields ``units`` from the attribute."""
        attrs = {
            "standard_name": "ocean_sigma_coordinate",
            "units": "1",
            "positive": "up",
        }
        ds, rg = _mem_layer_group(_SIGMA, attrs)
        coord = parse_layer_coordinate(rg, "mesh2d")
        assert coord.units == "1", (
            f"units must fall back to the attribute, got {coord.units!r}"
        )
        assert coord.positive == "up", coord
        del rg, ds

    def test_a_file_without_a_vertical_coordinate_yields_none(self):
        """A group whose only 1-D array declares no matching ``standard_name`` yields ``None``."""
        ds, rg = _mem_layer_group(_SIGMA, {"standard_name": "sea_water_salinity"})
        assert parse_layer_coordinate(rg, "mesh2d") is None, (
            "a non-vertical array must not match"
        )
        del rg, ds

    def test_units_are_none_when_the_file_declares_none(self, tmp_path):
        """An undeclared ``units`` reads as ``None``, not as the empty string."""
        out = tmp_path / "fm3d_nounits.nc"
        _write_fm_map(out, units=None)
        coord = MeshDataset.read_file(out).layer_coordinate
        assert coord.units is None, (
            f"expected None for an absent unit, got {coord.units!r}"
        )

    def test_a_non_string_positive_is_discarded(self, tmp_path):
        """A numeric ``positive`` is not a CF sense, so it is dropped rather than carried."""
        out = tmp_path / "fm3d_badpositive.nc"
        _write_fm_map(out, positive=1)
        coord = MeshDataset.read_file(out).layer_coordinate
        assert coord.positive is None, (
            f"expected None for a numeric sense, got {coord.positive!r}"
        )
        np.testing.assert_allclose(coord.values, _SIGMA)


def _mem_two_mesh_group(
    *, include_mesh2d: bool = True
) -> tuple[gdal.Dataset, gdal.Group]:
    """Build an in-memory group whose candidates are qualified by two different mesh names.

    D-Flow FM qualifies both the variable and its dimension with the mesh name
    (``mesh2d_layer_sigma`` over ``nmesh2d_layer``), which is what lets a reader tell two
    topologies' vertical coordinates apart.

    Args:
        include_mesh2d: Also write the ``mesh2d`` candidate (4 values). ``False`` leaves only
            the ``mesh1d`` one (3 values), i.e. a file where the read mesh has no coordinate.

    Returns:
        tuple: The dataset (held so the group stays alive) and its root group.
    """
    ds = gdal.GetDriverByName("MEM").CreateMultiDimensional("two_mesh")
    rg = ds.GetRootGroup()
    attrs = {"standard_name": "ocean_sigma_coordinate", "units": "1", "positive": "up"}
    dim_1d = rg.CreateDimension("nmesh1d_layer", None, None, 3)
    one = rg.CreateMDArray(
        "mesh1d_layer_sigma", [dim_1d], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    )
    one.Write(np.array([-0.8, -0.5, -0.2]))
    write_attributes_to_md_array(one, dict(attrs))
    if include_mesh2d:
        dim_2d = rg.CreateDimension("nmesh2d_layer", None, None, 4)
        two = rg.CreateMDArray(
            "mesh2d_layer_sigma",
            [dim_2d],
            gdal.ExtendedDataType.Create(gdal.GDT_Float64),
        )
        two.Write(np.ascontiguousarray(_SIGMA))
        write_attributes_to_md_array(two, dict(attrs))
    return ds, rg


class TestLayerCoordinateMeshScoping:
    """A multi-topology file must not hand one mesh's coordinate to another (#1743)."""

    def test_the_read_mesh_gets_its_own_candidate(self):
        """With both meshes' coordinates present, each mesh resolves to its own."""
        ds, rg = _mem_two_mesh_group()
        try:
            two = parse_layer_coordinate(rg, "mesh2d", ("mesh1d", "mesh2d"))
            one = parse_layer_coordinate(rg, "mesh1d", ("mesh1d", "mesh2d"))
        finally:
            del rg
            ds = None
        assert two.name == "mesh2d_layer_sigma", two
        np.testing.assert_allclose(two.values, _SIGMA)
        assert one.name == "mesh1d_layer_sigma", one
        assert one.n_layer == 3, one

    def test_a_mesh_without_its_own_candidate_gets_none(self):
        """A mesh whose file-mates own every candidate gets none, not another's."""
        ds, rg = _mem_two_mesh_group(include_mesh2d=False)
        try:
            picked = parse_layer_coordinate(rg, "mesh2d", ("mesh1d", "mesh2d"))
        finally:
            del rg
            ds = None
        assert picked is None, (
            f"mesh2d must not inherit mesh1d's coordinate, got {picked}"
        )


class TestLayerCoordinateDerivations:
    """Which derivations carry the coordinate and which drop it (#1743)."""

    @pytest.fixture
    def layered(self, tmp_path) -> MeshDataset:
        """A 3-D map read back off disk, carrying a four-level sigma coordinate.

        Returns:
            MeshDataset: The dataset under test.
        """
        out = tmp_path / "fm3d.nc"
        _write_fm_map(out)
        return MeshDataset.read_file(out)

    def test_copy_carries_the_coordinate(self, layered):
        """A deep copy preserves the vertical axis, so it keeps the coordinate's values.

        Asserted by value, not identity: ``copy`` is documented as deep, so a future change
        that also copied the coordinate would still satisfy the contract.
        """
        copied = layered.copy().layer_coordinate
        assert copied is not None, "copy must carry the layer coordinate"
        np.testing.assert_allclose(copied.values, layered.layer_coordinate.values)

    @pytest.mark.parametrize(
        "edit",
        [
            pytest.param(
                lambda md: md.set_global_attribute("source", "test"), id="set_global"
            ),
            pytest.param(
                lambda md: md.delete_global_attribute("institution"), id="delete_global"
            ),
        ],
    )
    def test_attribute_edits_carry_the_coordinate(self, layered, edit):
        """Editing a global attribute touches no axis, so the coordinate survives.

        Args:
            layered: The 3-D dataset fixture.
            edit: The attribute edit to apply.
        """
        assert edit(layered).layer_coordinate is layered.layer_coordinate, (
            "a global-attribute edit must carry the layer coordinate"
        )

    def test_an_element_subset_carries_the_coordinate(self, layered):
        """A spatial subset renumbers elements but not layers, so the coordinate survives."""
        subset = layered.spatial.crop(bbox=(0.0, 0.0, 0.8, 0.8))
        assert subset.mesh.n_face == 1, subset.mesh.n_face
        assert subset.layer_coordinate is layered.layer_coordinate, (
            "a spatial subset leaves the vertical axis alone, so it must keep the coordinate"
        )

    def test_reprojection_carries_the_coordinate(self, layered):
        """Reprojection moves nodes, not layers, so the coordinate survives ``to_crs``."""
        reprojected = layered.spatial.to_crs(4326)
        assert reprojected.n_layer == 4, reprojected.n_layer
        assert reprojected.layer_coordinate is not None, (
            "to_crs is a horizontal operation; it must keep the vertical coordinate"
        )
        np.testing.assert_allclose(reprojected.layer_coordinate.values, _SIGMA)

    def test_sel_layer_resolves_against_the_file_coordinate(self, layered):
        """``sel_layer`` matches a real sigma value, not just a layer position."""
        picked = layered.selection.sel_layer(-0.625)
        expected = layered.selection.isel_layer(1)
        np.testing.assert_allclose(
            picked.data_vars["mesh2d_sa1"].data, expected.data_vars["mesh2d_sa1"].data
        )

    def test_sel_layer_rejects_a_value_not_in_the_coordinate(self, layered):
        """An unknown value names the coordinate it was matched against."""
        with pytest.raises(ValueError, match="-0.875"):
            layered.selection.sel_layer(42.0)

    def test_sel_layer_still_selects_by_position_without_a_coordinate(self, tmp_path):
        """With no vertical coordinate in the file, positional selection is unchanged."""
        out = tmp_path / "fm3d_nocoord.nc"
        _write_fm_map(out, standard_name="sea_water_salinity")
        md = MeshDataset.read_file(out)
        assert md.layer_coordinate is None, md.layer_coordinate
        picked = md.selection.sel_layer(1)
        expected = md.selection.isel_layer(1)
        np.testing.assert_allclose(
            picked.data_vars["mesh2d_sa1"].data, expected.data_vars["mesh2d_sa1"].data
        )

    def test_isel_layer_slices_the_coordinate(self, layered):
        """Selecting a subset of layers slices the coordinate to match, not leaves it stale."""
        picked = layered.selection.isel_layer(slice(0, 2))
        assert picked.n_layer == 2, picked.n_layer
        np.testing.assert_allclose(picked.layer_coordinate.values, _SIGMA[:2])

    def test_isel_layer_slices_the_coordinate_for_a_list(self, layered):
        """A list of layer positions picks those same positions out of the coordinate."""
        picked = layered.selection.isel_layer([0, 2])
        np.testing.assert_allclose(picked.layer_coordinate.values, _SIGMA[[0, 2]])

    def test_isel_layer_with_a_scalar_drops_the_coordinate(self, layered):
        """A scalar index collapses the layer axis, so the coordinate goes with it."""
        picked = layered.selection.isel_layer(1)
        assert picked.n_layer is None, picked.n_layer
        assert picked.layer_coordinate is None, (
            f"a collapsed layer axis must drop the coordinate, got {picked.layer_coordinate}"
        )

    def test_collapsing_a_ragged_layer_drops_the_coordinate(self):
        """The layer-removing ragged path drops the coordinate along with the volume topology."""
        topology = VolumeTopology(
            layer_count=np.array([2, 1]), volume_offset=np.array([0, 2, 3])
        )
        variable = MeshVariable(
            name="sal",
            location="volume",
            mesh_name="mesh2d",
            shape=(3,),
            dimensions=("mesh2d_nVolumes",),
            _data=np.arange(3.0),
        )
        md = MeshDataset(
            two_triangle_mesh(),
            {"sal": variable},
            {},
            volume_topology=topology,
            layer_coordinate=LayerCoordinate(
                values=np.array([-0.75, -0.25]),
                standard_name="ocean_sigma_coordinate",
            ),
        )
        collapsed = md.selection.collapse_layer(0)
        assert collapsed.volume_topology is None, collapsed.volume_topology
        assert collapsed.layer_coordinate is None, (
            f"collapsing the layer axis must drop the coordinate, got "
            f"{collapsed.layer_coordinate}"
        )


class TestLayerCoordinateModel:
    """The :class:`LayerCoordinate` value object itself (#1743)."""

    def test_n_layer_counts_the_values_of_an_in_memory_coordinate(self):
        """A coordinate built in memory reports one layer per value."""
        coord = LayerCoordinate(
            values=np.array([-0.875, -0.625, -0.375, -0.125]),
            standard_name="ocean_sigma_coordinate",
            units="1",
            positive="up",
        )
        assert coord.n_layer == 4, f"expected 4 layer centres, got {coord.n_layer}"

    def test_metadata_is_optional(self):
        """Only ``values`` is required; every metadata field defaults to ``None``."""
        coord = LayerCoordinate(values=np.array([-0.5]))
        assert coord.n_layer == 1, coord.n_layer
        assert coord.standard_name is None, coord.standard_name
        assert coord.units is None, coord.units
        assert coord.positive is None, coord.positive
        assert coord.name is None, coord.name

    def test_the_exported_standard_names_are_the_two_cf_vertical_forms(self):
        """The matched ``standard_name`` set is the sigma / z-level pair, in that order."""
        assert LAYER_COORDINATE_STANDARD_NAMES == (
            "ocean_sigma_coordinate",
            "ocean_zlevel_coordinate",
        ), LAYER_COORDINATE_STANDARD_NAMES
