"""#1743: surface the vertical (sigma / z-level) layer coordinate when reading a 3-D UGRID map.

A 3-D D-Flow FM map already reads with its layer *axis* modelled -- ``n_layer`` is populated and
``selection.isel_layer`` indexes each variable on its own layer axis -- but the vertical coordinate
itself (``mesh2d_layer_sigma``, an ``ocean_sigma_coordinate``) was dropped, so a caller knew a
variable had four layers but not what depths they were. The uniform-layer model had nowhere to hold
them: ``layer_z`` lives only inside the ragged ``VolumeTopology``, which does not apply to a uniform
FM map. ``MeshDataset.layer_coordinate`` is that home.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal
from pyproj import CRS

from pyramids.cli import main as cli_main
from pyramids.netcdf.cf import write_attributes_to_md_array, write_global_attributes
from pyramids.netcdf.ugrid.dataset import MeshDataset
from pyramids.netcdf.ugrid.io import (
    _element_dimensions,
    _owned_by_mesh,
    parse_layer_coordinate,
    write_layer_coordinate,
    write_ugrid_topology,
)
from pyramids.netcdf.ugrid.models import (
    LAYER_COORDINATE_STANDARD_NAMES,
    LayerCoordinate,
    MeshTopologyInfo,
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

    @pytest.mark.parametrize(
        "standard_name",
        ["depth", "altitude", "ocean_s_coordinate", "ocean_sigma_coordinate"],
    )
    def test_real_cf_vertical_names_are_surfaced(self, tmp_path, standard_name):
        """Every CF vertical ``standard_name`` the project recognises is matched (#1743 M1).

        These are names that exist in the CF standard-name table. ``ocean_zlevel_coordinate``,
        matched by an earlier revision, does not -- so a fixed-depth map declaring ``depth``
        read back with no coordinate at all.

        Args:
            tmp_path: pytest temporary directory.
            standard_name: The CF vertical standard name under test.
        """
        out = tmp_path / f"fm3d_{standard_name}.nc"
        values = np.array([-30.0, -20.0, -10.0, -2.5])
        _write_fm_map(
            out, standard_name=standard_name, units="m", coordinate_values=values
        )
        coord = MeshDataset.read_file(out).layer_coordinate
        assert coord is not None, (
            f"{standard_name} must be recognised as a layer coordinate"
        )
        assert coord.standard_name == standard_name, coord
        np.testing.assert_allclose(coord.values, values)

    def test_the_invented_zlevel_name_is_not_matched(self, tmp_path):
        """``ocean_zlevel_coordinate`` is not a CF name, so it must not be advertised."""
        from pyramids.netcdf.ugrid.models import LAYER_COORDINATE_STANDARD_NAMES

        assert "ocean_zlevel_coordinate" not in LAYER_COORDINATE_STANDARD_NAMES

    def test_two_dimensional_map_has_no_layer_coordinate(self, tmp_path):
        """A 2-D map carries no vertical coordinate, so the attribute answers ``None``."""
        out = tmp_path / "fm2d.nc"
        _write_fm_map(out, layered=False)
        md = MeshDataset.read_file(out)
        assert md.layer_coordinate is None, md.layer_coordinate
        assert md.n_layer is None, md.n_layer


class TestLayerCoordinateIsNotAnElementField:
    """A vertical field over elements is not a layer coordinate (#1743, round-2 regression)."""

    def test_a_per_node_bed_level_is_not_read_as_a_layer_coordinate(self):
        """``mesh2d_node_z`` (a CF vertical name over nNodes) must not become the coordinate.

        Widening the matched ``standard_name`` set to the project's full CF vertical list made
        this reachable: a per-node bed level is a 1-D array with a vertical ``standard_name``,
        so the name and the rank alone cannot tell it from a layer axis. It is excluded because
        it sits on an element dimension and is itself a data variable.
        """
        path = Path("tests/data/netcdf/ugrid/ugrid.nc")
        if not path.exists():
            pytest.skip(f"fixture {path} not present")
        md = MeshDataset.read_file(path)
        assert "mesh2d_node_z" in md.variables, sorted(md.variables)
        assert md.layer_coordinate is None, (
            f"a per-node field must not be read as the layer coordinate, got "
            f"{md.layer_coordinate}"
        )


class TestLayerCoordinateRoundTrip:
    """``read -> to_file -> read`` must not lose the vertical coordinate (#1743 M2)."""

    def test_to_file_round_trips_the_coordinate(self, tmp_path):
        """The written file carries the coordinate back, values and CF metadata intact."""
        src = tmp_path / "fm3d.nc"
        _write_fm_map(src)
        original = MeshDataset.read_file(src)
        out = tmp_path / "written.nc"
        original.io.to_file(out)
        back = MeshDataset.read_file(out).layer_coordinate
        assert back is not None, "to_file must not drop the layer coordinate"
        np.testing.assert_allclose(back.values, _SIGMA)
        assert back.standard_name == "ocean_sigma_coordinate", back
        assert back.units == "1", back
        assert back.positive == "up", back

    def test_round_trip_keeps_the_layer_axis_consistent(self, tmp_path):
        """The written file's coordinate length still matches its own ``n_layer``."""
        src = tmp_path / "fm3d.nc"
        _write_fm_map(src)
        out = tmp_path / "written.nc"
        MeshDataset.read_file(src).io.to_file(out)
        back = MeshDataset.read_file(out)
        assert back.n_layer == 4, back.n_layer
        assert back.layer_coordinate.n_layer == back.n_layer

    def test_a_dataset_without_a_coordinate_writes_none(self, tmp_path):
        """A 2-D dataset writes no vertical coordinate variable."""
        src = tmp_path / "fm2d.nc"
        _write_fm_map(src, layered=False)
        out = tmp_path / "written2d.nc"
        MeshDataset.read_file(src).io.to_file(out)
        assert MeshDataset.read_file(out).layer_coordinate is None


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
        assert md.variables["mesh2d_sa1"].data.shape == (3, 4, 2)
        assert md.selection.isel_layer(1).variables["mesh2d_sa1"].data.shape == (3, 2)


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

    def test_an_unopenable_name_is_skipped_rather_than_raising(self):
        """A name the enumeration advertises but cannot open is skipped, not fatal.

        The scan opens every array in the root group, so one unopenable name would otherwise
        abort the whole read; it goes through ``open_mdarray``, which folds GDAL's
        ``RuntimeError`` into ``None``.
        """
        attrs = {"standard_name": "ocean_sigma_coordinate", "units": "1"}
        ds, rg = _mem_layer_group(_SIGMA, attrs)
        coord = parse_layer_coordinate(
            _GroupWithAGhostName(rg, "not_an_array"), "mesh2d"
        )
        assert coord is not None, "the ghost name must not hide the real candidate"
        assert coord.name == "sigma", f"expected the real array, got {coord.name!r}"
        del rg, ds


class _GroupWithAGhostName:
    """A root group that advertises one array name it cannot open.

    Delegates everything the scan uses to a real GDAL group, so only the unopenable name is
    synthetic.
    """

    def __init__(self, group: gdal.Group, ghost: str) -> None:
        """Wrap ``group``, adding ``ghost`` to the names it enumerates.

        Args:
            group: The real root group to delegate to.
            ghost: An array name that does not exist in ``group``.
        """
        self._group = group
        self._ghost = ghost

    def GetMDArrayNames(self) -> list[str]:  # noqa: N802 - mirrors the GDAL API
        """The real group's array names, with the ghost name first.

        Returns:
            list: The advertised names.
        """
        return [self._ghost, *(self._group.GetMDArrayNames() or [])]

    def OpenMDArray(self, name: str):  # noqa: N802 - mirrors the GDAL API
        """Open ``name`` on the real group.

        Args:
            name: The array name to open.

        Returns:
            The opened array, or ``None`` for the ghost name.
        """
        return self._group.OpenMDArray(name)


class TestOwnedByMesh:
    """The ownership predicate `parse_layer_coordinate` scopes its candidates with (#1743)."""

    @pytest.mark.parametrize(
        "var_name, dim_name, mesh_name, expected",
        [
            pytest.param(
                "mesh2d_layer_sigma", "nmesh2d_layer", "mesh2d", True, id="variable"
            ),
            pytest.param("sigma", "nmesh2d_layer", "mesh2d", True, id="dimension_only"),
            pytest.param("sigma", "layer", "mesh2d", False, id="unqualified"),
            pytest.param(
                "mesh1d_layer_sigma",
                "nmesh1d_layer",
                "mesh2d",
                False,
                id="another_mesh",
            ),
            pytest.param(
                "mesh2d_layer_sigma",
                "nmesh2d_layer",
                "mesh",
                False,
                id="prefix_of_a_mesh",
            ),
        ],
    )
    def test_ownership_is_decided_on_the_mesh_prefix(
        self, var_name, dim_name, mesh_name, expected
    ):
        """Either half may carry the ``<mesh>_`` prefix, and a bare substring does not count.

        Args:
            var_name: The candidate array's name.
            dim_name: The name of the candidate's single dimension.
            mesh_name: The mesh to test ownership against.
            expected: Whether the candidate belongs to ``mesh_name``.

        Test scenario:
            The last case is the reason the predicate matches ``f"{mesh_name}_"`` rather than
            ``mesh_name``: a mesh called ``mesh`` is a substring of both ``mesh2d_layer_sigma``
            and ``nmesh2d_layer``, yet owns neither.
        """
        result = _owned_by_mesh(var_name, dim_name, mesh_name)
        assert result is expected, (
            f"_owned_by_mesh({var_name!r}, {dim_name!r}, {mesh_name!r}) should be "
            f"{expected}, got {result}"
        )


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

    def test_a_mesh_whose_name_prefixes_another_claims_neither_candidate(self):
        """A mesh called ``mesh`` owns no candidate of ``mesh1d`` or ``mesh2d``.

        Test scenario:
            ``mesh`` is a substring of every name in the file -- ``mesh1d_layer_sigma`` over
            ``nmesh1d_layer`` and ``mesh2d_layer_sigma`` over ``nmesh2d_layer`` -- so a
            substring test would hand it the shortest of the two. Matching on the ``mesh_``
            prefix instead leaves both owned by the meshes that declared them, and ``mesh``
            gets ``None``.
        """
        ds, rg = _mem_two_mesh_group()
        try:
            picked = parse_layer_coordinate(rg, "mesh", ("mesh", "mesh1d", "mesh2d"))
        finally:
            del rg
            ds = None
        assert picked is None, (
            f"a name that merely prefixes mesh1d / mesh2d must claim neither, got {picked}"
        )

    def test_without_the_file_s_mesh_names_a_qualified_candidate_counts_as_unqualified(
        self,
    ):
        """The empty ``known_mesh_names`` default reads a qualified candidate as the file's one.

        Test scenario:
            Same group as :meth:`test_a_mesh_without_its_own_candidate_gets_none` -- only
            ``mesh1d``'s coordinate is present -- but the file's mesh names are not supplied.
            With no other mesh known to exist, nothing can be told apart from an unqualified
            array, so the candidate is taken rather than discarded. This is the single-topology
            path: a reader that passes the names gets the stricter answer.
        """
        ds, rg = _mem_two_mesh_group(include_mesh2d=False)
        try:
            picked = parse_layer_coordinate(rg, "mesh2d")
        finally:
            del rg
            ds = None
        assert picked is not None, (
            "with no known mesh names the lone candidate must be treated as unqualified"
        )
        assert picked.name == "mesh1d_layer_sigma", picked
        np.testing.assert_allclose(picked.values, [-0.8, -0.5, -0.2])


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
            picked.variables["mesh2d_sa1"].data, expected.variables["mesh2d_sa1"].data
        )

    def test_sel_layer_prefers_supplied_layer_values_over_the_file_coordinate(
        self, layered
    ):
        """A caller-supplied ``layer_values`` attribute outranks the file's sigma coordinate.

        Test scenario:
            The dataset carries both: four real sigma centres read off the file and a
            ``layer_values`` attribute a caller attached to the layered variable. Resolution
            must use the attribute, so a sigma value is no longer selectable.
        """
        layered.variables["mesh2d_sa1"].attributes["layer_values"] = [
            10.0,
            20.0,
            30.0,
            40.0,
        ]
        assert layered.layer_coordinate is not None, (
            "the file coordinate must still be there"
        )
        picked = layered.selection.sel_layer(20.0)
        expected = layered.selection.isel_layer(1)
        np.testing.assert_allclose(
            picked.variables["mesh2d_sa1"].data, expected.variables["mesh2d_sa1"].data
        )
        with pytest.raises(ValueError, match="20.0"):
            layered.selection.sel_layer(-0.625)

    def test_sel_layer_still_accepts_a_layer_position(self, layered):
        """A positional call keeps working on a file that declares a coordinate (#1743 H1).

        Before the coordinate was read, ``sel_layer(1)`` meant layer position 1 on any
        file-read mesh, and the CLI's ``--value`` is documented that way. Reading a coordinate
        must add selection by value, not take positional selection away.
        """
        picked = layered.selection.sel_layer(1)
        expected = layered.selection.isel_layer(1)
        np.testing.assert_allclose(
            picked.variables["mesh2d_sa1"].data, expected.variables["mesh2d_sa1"].data
        )

    def test_sel_layer_prefers_the_coordinate_over_the_position(self, layered):
        """When a value is both a coordinate value and an index, the coordinate wins."""
        assert layered.layer_coordinate.values[0] == -0.875
        by_value = layered.selection.sel_layer(-0.875)
        np.testing.assert_allclose(
            by_value.variables["mesh2d_sa1"].data,
            layered.selection.isel_layer(0).variables["mesh2d_sa1"].data,
        )

    def test_sel_layer_rejects_a_value_not_in_the_coordinate(self, layered):
        """An unknown value names the coordinate it was matched against."""
        with pytest.raises(ValueError, match="-0.875"):
            layered.selection.sel_layer(42.0)

    def test_the_rejection_names_the_coordinate_the_positions_and_the_way_out(
        self, layered
    ):
        """On a coordinate-bearing mesh the message names BOTH lists it tried (#1743 H1).

        Test scenario:
            ``42.0`` is neither a sigma value nor a layer position, so both resolution steps
            failed. The message has to say so -- naming only the coordinate would leave a
            caller who meant position 42 with no clue that positions were tried too -- and
            point at ``isel_layer`` for the positional intent.
        """
        with pytest.raises(ValueError) as exc_info:
            layered.selection.sel_layer(42.0)
        message = str(exc_info.value)
        assert "-0.875" in message, (
            f"the coordinate values must be named, got: {message}"
        )
        assert "nor a layer position in [0, 1, 2, 3]" in message, (
            f"the layer positions must be named too, got: {message}"
        )
        assert "isel_layer" in message, (
            f"the message must point at isel_layer, got: {message}"
        )

    def test_the_rejection_without_a_coordinate_names_no_second_list(self, tmp_path):
        """With no coordinate the labels ARE the positions, so they are named once.

        Test scenario:
            The counterpart of
            :meth:`test_the_rejection_names_the_coordinate_the_positions_and_the_way_out`:
            resolution had only one list to try, so repeating it as "nor a layer position in
            [...]" would be nonsense. The ``isel_layer`` pointer stays.
        """
        out = tmp_path / "fm3d_nocoord_err.nc"
        _write_fm_map(out, standard_name="sea_water_salinity")
        md = MeshDataset.read_file(out)
        assert md.layer_coordinate is None, md.layer_coordinate
        with pytest.raises(ValueError) as exc_info:
            md.selection.sel_layer(42.0)
        message = str(exc_info.value)
        assert "[0, 1, 2, 3]" in message, f"the positions must be named, got: {message}"
        assert "nor a layer position" not in message, (
            f"the one list must not be named twice, got: {message}"
        )
        assert "isel_layer" in message, (
            f"the message must point at isel_layer, got: {message}"
        )

    def test_sel_layer_still_selects_by_position_without_a_coordinate(self, tmp_path):
        """With no vertical coordinate in the file, positional selection is unchanged."""
        out = tmp_path / "fm3d_nocoord.nc"
        _write_fm_map(out, standard_name="sea_water_salinity")
        md = MeshDataset.read_file(out)
        assert md.layer_coordinate is None, md.layer_coordinate
        picked = md.selection.sel_layer(1)
        expected = md.selection.isel_layer(1)
        np.testing.assert_allclose(
            picked.variables["mesh2d_sa1"].data, expected.variables["mesh2d_sa1"].data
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

    @pytest.mark.parametrize(
        "values",
        [
            pytest.param([-0.9, -0.5, -0.1], id="list"),
            pytest.param((-0.9, -0.5, -0.1), id="tuple"),
            pytest.param(np.array([-9, -5, -1], dtype=np.int32), id="int_array"),
        ],
    )
    def test_values_are_coerced_to_a_one_dimensional_float64_array(self, values):
        """Whatever ``values`` is built from, it is stored as a 1-D ``float64`` array.

        Args:
            values: The input the coordinate is constructed from.

        Test scenario:
            A coordinate read from a file already holds a float array; one built from a list or
            an integer array must expose the same type, so the shape and dtype do not vary by
            provenance.
        """
        coord = LayerCoordinate(values=values, standard_name="ocean_sigma_coordinate")
        assert isinstance(coord.values, np.ndarray), (
            f"values must be coerced to an ndarray, got {type(coord.values).__name__}"
        )
        assert coord.values.dtype == np.float64, (
            f"expected float64, got {coord.values.dtype}"
        )
        assert coord.values.ndim == 1, f"expected 1-D, got {coord.values.ndim}-D"
        assert coord.n_layer == 3, f"expected 3 layer centres, got {coord.n_layer}"

    def test_a_multi_dimensional_values_is_rejected(self):
        """A 2-D ``values`` raises, because it would make ``n_layer`` meaningless.

        Test scenario:
            ``n_layer`` is ``values.size``, so a ``(2, 3)`` input would silently report six
            layers. The error names the rank and the shape it was given.
        """
        with pytest.raises(ValueError, match="must be a 1-D array") as exc_info:
            LayerCoordinate(values=np.zeros((2, 3)))
        message = str(exc_info.value)
        assert "2-D" in message, f"the error should name the rank, got: {message}"
        assert "(2, 3)" in message, f"the error should name the shape, got: {message}"

    def test_the_matched_names_are_the_projects_curated_cf_vertical_set(self):
        """The matched names are the project's one CF vertical set, not a second list (#1743 M1).

        Asserted against ``base.crs.VERTICAL_STANDARD_NAMES`` rather than a literal, so the two
        cannot drift apart again -- a bespoke tuple here previously advertised
        ``ocean_zlevel_coordinate``, which is not a CF standard name.
        """
        from pyramids.base.crs import VERTICAL_STANDARD_NAMES

        assert LAYER_COORDINATE_STANDARD_NAMES == tuple(sorted(VERTICAL_STANDARD_NAMES))
        assert "ocean_sigma_coordinate" in LAYER_COORDINATE_STANDARD_NAMES
        assert "depth" in LAYER_COORDINATE_STANDARD_NAMES


class TestElementDimensionNames:
    """The element-dimension census `parse_layer_coordinate` is scoped with (#1743)."""

    def test_a_named_coordinate_contributes_its_dimension(self):
        """A topology naming a coordinate variable yields that variable's dimension name.

        Test scenario:
            The census is read off the topology's own coordinate arrays rather than guessed
            from the mesh name, because a foreign file names its dimensions as it likes. The
            in-memory group's lone array sits on a dimension called ``layer``, so that is the
            name reported -- whatever the variable itself is called.
        """
        ds, rg = _mem_layer_group(_SIGMA, {"standard_name": "ocean_sigma_coordinate"})
        try:
            topo_info = MeshTopologyInfo(
                mesh_name="mesh2d",
                topology_dimension=2,
                node_x_var="sigma",
                node_y_var="sigma",
            )
            names = _element_dimensions(rg, topo_info)
        finally:
            del rg
            ds = None
        assert names == {"node": "layer"}, (
            f"expected the array's dimension name, got {names}"
        )

    def test_a_blank_or_unopenable_name_is_skipped_rather_than_raising(self):
        """A topology naming nothing openable yields an empty census, not an error.

        Test scenario:
            Two ways a slot can fail to name a real array: a foreign file leaves the optional
            face / edge coordinates unset (so the field is ``None`` or ``""``), and a file can
            advertise a coordinate variable that will not open. Both are skipped, because the
            census only tightens the layer-coordinate match -- an empty one just leaves
            :func:`parse_layer_coordinate` as permissive as it was before the exclusion.
        """
        ds, rg = _mem_layer_group(_SIGMA, {"standard_name": "ocean_sigma_coordinate"})
        try:
            topo_info = MeshTopologyInfo(
                mesh_name="mesh2d",
                topology_dimension=2,
                node_x_var="",
                node_y_var="not_an_array",
                face_x_var=None,
            )
            names = _element_dimensions(rg, topo_info)
        finally:
            del rg
            ds = None
        assert names == {}, f"nothing openable was named, got {names}"


class TestParseLayerCoordinateExclusions:
    """Each round-2 exclusion rejects an element field on its own (#1743)."""

    @pytest.fixture
    def candidate(self):
        """An in-memory group holding one array ``sigma`` on a dimension ``layer``.

        Yields:
            gdal.Group: The root group, kept alive for the duration of the test.
        """
        ds, rg = _mem_layer_group(
            _SIGMA, {"standard_name": "ocean_sigma_coordinate", "units": "1"}
        )
        yield rg
        del rg
        ds = None  # noqa: F841

    def test_a_candidate_that_is_a_data_variable_is_excluded(self, candidate):
        """Being read as mesh data disqualifies a candidate on its own.

        Test scenario:
            ``element_dims`` is left empty, so the dimension test cannot fire -- the array is
            rejected purely because it is one of the file's data variables. The shipped
            regression (a per-node bed level) trips both exclusions at once, which would leave
            either one free to rot.
        """
        picked = parse_layer_coordinate(
            candidate, "mesh2d", data_variables={"sigma"}, element_dims=()
        )
        assert picked is None, f"a data variable must not be a coordinate, got {picked}"

    def test_a_candidate_on_an_element_dimension_is_excluded(self, candidate):
        """Sitting on one of the mesh's element dimensions disqualifies a candidate on its own.

        Test scenario:
            ``data_variables`` is left empty, so only the dimension test can fire: the array's
            single dimension is declared to be an element dimension, which makes it a field
            over nodes / faces / edges rather than over layers.
        """
        picked = parse_layer_coordinate(
            candidate, "mesh2d", data_variables=(), element_dims={"layer"}
        )
        assert picked is None, (
            f"an element-dimension field must not be a coordinate, got {picked}"
        )

    def test_neither_exclusion_rejects_a_genuine_layer_coordinate(self, candidate):
        """Both exclusions supplied, but naming other things, still leave the coordinate.

        Test scenario:
            The guard against the exclusions becoming a blanket refusal: a real vertical
            coordinate is neither a data variable nor on an element dimension, so passing both
            sets must change nothing.
        """
        picked = parse_layer_coordinate(
            candidate,
            "mesh2d",
            data_variables={"mesh2d_sa1", "mesh2d_s1"},
            element_dims={"mesh2d_nNodes", "mesh2d_nFaces"},
        )
        assert picked is not None, "the real coordinate must survive both exclusions"
        np.testing.assert_allclose(picked.values, _SIGMA)


class TestWriteLayerCoordinate:
    """Writing a coordinate that carries neither a name nor any CF metadata (#1743 M2)."""

    @pytest.fixture
    def written(self):
        """Write a bare in-memory coordinate (no name, no metadata) into a MEM root group.

        Every coordinate the reader produces comes from a file, so it always has a name and at
        least a ``standard_name``; one built in memory need not, which is the shape this
        fixture pins.

        Yields:
            tuple: The root group written into and the dimension map handed to the writer.
        """
        ds = gdal.GetDriverByName("MEM").CreateMultiDimensional("layer_write")
        rg = ds.GetRootGroup()
        dims: dict = {}
        write_layer_coordinate(
            rg, "mesh2d", LayerCoordinate(values=[-0.75, -0.25]), dims
        )
        yield rg, dims
        del rg
        ds = None  # noqa: F841

    def test_a_nameless_coordinate_gets_a_mesh_qualified_name(self, written):
        """With no source name, the array is named ``{mesh}_layer_coordinate``.

        Test scenario:
            The fallback has to stay mesh-qualified, because that prefix is exactly what
            :func:`~pyramids.netcdf.ugrid.io.parse_layer_coordinate`'s per-mesh scoping matches
            on -- an unqualified name would be claimed by whichever topology read the file
            first.
        """
        rg, _ = written
        names = rg.GetMDArrayNames() or []
        assert "mesh2d_layer_coordinate" in names, (
            f"expected the mesh-qualified fallback name, got {names}"
        )
        values = rg.OpenMDArray("mesh2d_layer_coordinate").ReadAsArray()
        np.testing.assert_allclose(values, [-0.75, -0.25])

    def test_a_coordinate_with_no_metadata_writes_no_attributes(self, written):
        """``standard_name`` / ``units`` / ``positive`` all unset writes a bare array.

        Test scenario:
            Each of the three is written only when present, and the attribute call is skipped
            entirely when none is -- so the file declares no empty ``standard_name`` that a
            reader would then have to special-case.
        """
        rg, _ = written
        attrs = rg.OpenMDArray("mesh2d_layer_coordinate").GetAttributes() or []
        assert attrs == [], (
            f"a coordinate with no metadata must write no attributes, got "
            f"{[attr.GetName() for attr in attrs]}"
        )

    def test_the_layer_dimension_is_published_to_the_dimension_map(self, written):
        """The writer records its layer dimension so a later writer can reuse it."""
        _, dims = written
        assert "mesh2d_nLayers" in dims, f"expected the layer dimension, got {dims}"
        assert dims["mesh2d_nLayers"].GetSize() == 2, dims["mesh2d_nLayers"].GetSize()


class TestLayerCoordinateThroughTheCli:
    """``pyramids mesh select sel-layer`` on a file that declares a coordinate (#1743 H1)."""

    def test_a_layer_position_still_selects_through_the_cli(self, tmp_path):
        """``--value 1`` keeps meaning layer position 1, as the command documents.

        Test scenario:
            The CLI's ``--value`` is parsed as a float and has always been positional on a
            file-read mesh (the reader never populated ``layer_values``). Reading the file's
            sigma coordinate must add selection by depth without breaking this call, which is
            the regression the labels-then-positions fallback exists for.
        """
        src = tmp_path / "fm3d_cli.nc"
        _write_fm_map(src)
        out = tmp_path / "cli_by_position.nc"
        code = cli_main(
            ["mesh", "select", "sel-layer", str(src), str(out), "--value", "1"]
        )
        assert code == 0, f"the CLI must still accept a layer position, got {code}"
        expected = MeshDataset.read_file(src).selection.isel_layer(1)
        np.testing.assert_allclose(
            MeshDataset.read_file(out).variables["mesh2d_sa1"].data,
            expected.variables["mesh2d_sa1"].data,
        )

    def test_a_sigma_value_selects_through_the_cli(self, tmp_path):
        """``--value -0.625`` resolves against the file's own sigma coordinate."""
        src = tmp_path / "fm3d_cli.nc"
        _write_fm_map(src)
        out = tmp_path / "cli_by_value.nc"
        code = cli_main(
            ["mesh", "select", "sel-layer", str(src), str(out), "--value", "-0.625"]
        )
        assert code == 0, f"the CLI must select by sigma value, got {code}"
        expected = MeshDataset.read_file(src).selection.isel_layer(1)
        np.testing.assert_allclose(
            MeshDataset.read_file(out).variables["mesh2d_sa1"].data,
            expected.variables["mesh2d_sa1"].data,
        )
