"""#1739: write a mesh1d discretisation together with its network1d branch layer.

The 1D writers existed separately (`write_ugrid_1d_topology` #1700, `write_ugrid_network1d`
#1702) but no single call wrote both, so `MeshDataset.io.to_file` on a 1D dataset emitted only
`mesh1d` and dropped the `network1d` branch layer. `io.to_file(path, network=...)` (and the
`write_ugrid_1d_model` primitive) must now write both topologies into one file with the
`coordinate_space` link, so a Deltares `net.nc` round-trips faithfully.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal
from pyproj import CRS

from pyramids.netcdf.cf import write_attributes_to_md_array
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid._drivers import MESH_DRIVER_API_VERSION
from pyramids.netcdf.ugrid.branches import Network
from pyramids.netcdf.ugrid.io import parse_network1d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.models import MeshVariable
from tests.netcdf.ugrid.conftest import (
    make_two_triangle_ds,
    md_attrs,
    mdarray_names,
    mesh_topologies,
)

pytestmark = pytest.mark.core


def _dataset() -> MeshDataset:
    """A 3-node 1D discretisation dataset (EPSG:4326)."""
    return MeshDataset.from_mesh1d(
        node_x=np.array([0.0, 1.0, 2.0]),
        node_y=np.array([0.0, 0.0, 0.0]),
        edge_node_connectivity=np.array([[0, 1], [1, 2]]),
        epsg=4326,
    )


def _network(branch_ids=("A", "B"), edge_length=(2.0, 2.0)) -> Network:
    """A two-branch network sharing the dataset's CRS.

    Args:
        branch_ids: The two branch identifiers. Strings by default (the Deltares idiom);
            integers exercise the parser's numeric arm.
        edge_length: The two declared branch lengths, or ``None`` for a layer that declares
            none.

    Returns:
        Network: The two-branch network.
    """
    return Network(
        branch_ids=list(branch_ids),
        geom_x=np.array([0.0, 1.0, 2.0, 0.0, 0.0]),
        geom_y=np.array([0.0, 0.0, 0.0, 1.0, 3.0]),
        vertices_per_branch=np.array([3, 2]),
        edge_length=None if edge_length is None else np.array(edge_length, dtype=float),
        crs=4326,
    )


def _parsed(path, mesh_name: str = "network1d") -> Network | None:
    """Parse the branch layer out of a written file, closing the store afterwards.

    Args:
        path: The written NetCDF file.
        mesh_name: The branch-layer topology name to look for.

    Returns:
        Network | None: Whatever :func:`parse_network1d` answered.
    """
    ds = gdal.OpenEx(str(path), gdal.OF_MULTIDIM_RASTER)
    try:
        parsed = parse_network1d(ds.GetRootGroup(), mesh_name)
    finally:
        ds = None
    return parsed


def _branch_layer_without(*omit: str) -> gdal.Group:
    """Build an in-memory ``network1d`` branch layer missing the named variables.

    The writer always emits ``network1d_branch_id``, so the parser's positional-numbering
    fallback is only reachable from a group that was not built by it -- a real driver reading
    a third-party file that declares geometry but no identifiers.

    Args:
        *omit: Suffixes to leave out, e.g. ``"branch_id"`` or ``"edge_length"``.

    Returns:
        gdal.Group: The root group of an in-memory multidimensional store, which owns the arrays
        built below and stays readable without a handle on the dataset. It holds no Python
        back-reference to that dataset -- ``GetRootGroup`` sets none -- so do not rely on one.
    """
    store = gdal.GetDriverByName("MEM").CreateMultiDimensional("branch_layer")
    rg = store.GetRootGroup()
    branch_dim = rg.CreateDimension("network1d_nBranches", None, None, 2)
    vertex_dim = rg.CreateDimension("network1d_nGeometryNodes", None, None, 5)
    f64 = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    for name, values in (
        ("geom_x", np.array([0.0, 1.0, 2.0, 0.0, 0.0])),
        ("geom_y", np.array([0.0, 0.0, 0.0, 1.0, 3.0])),
    ):
        rg.CreateMDArray(f"network1d_{name}", [vertex_dim], f64).Write(values)
    rg.CreateMDArray(
        "network1d_geom_node_count",
        [branch_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Int32),
    ).Write(np.array([3, 2], dtype=np.int32))
    if "branch_id" not in omit:
        rg.CreateMDArray(
            "network1d_branch_id",
            [branch_dim],
            gdal.ExtendedDataType.Create(gdal.GDT_Int64),
        ).Write(np.array([7, 9], dtype=np.int64))
    if "edge_length" not in omit:
        rg.CreateMDArray("network1d_edge_length", [branch_dim], f64).Write(
            np.array([2.0, 2.0])
        )
    return rg


def _branch_layer_with_crs_vars(*variables: tuple[str, dict]) -> gdal.Group:
    """Build an in-memory branch layer carrying the named CRS-candidate variables.

    Extends :func:`_branch_layer_without` rather than rebuilding the geometry, because the
    parser only reaches the CRS scan once the geometry arrays are present.

    Args:
        *variables: ``(variable_name, attributes)`` pairs, created in the order given. Each
            becomes a scalar ``Int32`` array carrying those attributes, the shape
            :func:`pyramids.netcdf.ugrid.io._write_crs_variable` writes.

    Returns:
        gdal.Group: Root group of the in-memory store, ready for :func:`parse_network1d`.
    """
    rg = _branch_layer_without()
    scalar_dim = rg.CreateDimension("crs_scalar", None, None, 1)
    for name, attrs in variables:
        arr = rg.CreateMDArray(
            name, [scalar_dim], gdal.ExtendedDataType.Create(gdal.GDT_Int32)
        )
        arr.Write(np.array([0], dtype=np.int32))
        write_attributes_to_md_array(arr, dict(attrs))
    return rg


class _AttachNodeResultsDriver:
    """A results-only driver attaching one node variable, for the derivation test.

    The shared ``RecordingMeshDriver`` reads a mesh; this one carries values and no topology,
    which is the ``attach_data`` route. It skips the element-count check real drivers make,
    because the mesh here is a 1D chain with no faces.
    """

    name = "attach1dres"
    long_name = "1D node results (fake)"
    suffixes = (".res",)
    api_version = MESH_DRIVER_API_VERSION
    capabilities = frozenset({"needs_mesh", "read_data"})

    def can_open(self, path: str) -> bool:
        """Claim any file offered."""
        return True

    def read_data(self, path, dataset, *, lazy=True):
        """Return one zero-filled node variable sized to the dataset's mesh."""
        n_node = dataset.mesh.n_node
        return {
            "discharge": MeshVariable(
                name="discharge",
                location="node",
                mesh_name=dataset.mesh_name,
                shape=(n_node,),
                _data=np.zeros(n_node),
            )
        }


class TestMesh1dWritesItsNetwork:
    """``Mesh1d.to_file(network=...)`` writes the discretisation with its branch layer (#1752)."""

    def test_both_topologies_from_mesh1d(self, tmp_path):
        """A Mesh1d given its network writes mesh1d AND network1d, not just the mesh."""
        out = tmp_path / "from_mesh1d.nc"
        chain = Mesh1d.from_arrays(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([[0, 1], [1, 2]]),
        )
        chain.to_file(out, network=_network())
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("network1d") == 1, topos

    def test_without_a_network_only_the_discretisation(self, tmp_path):
        """The default is unchanged: no network argument writes only mesh1d."""
        out = tmp_path / "mesh1d_only.nc"
        chain = Mesh1d.from_arrays(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([[0, 1], [1, 2]]),
        )
        chain.to_file(out)
        assert mesh_topologies(out) == {"mesh1d": 1}, mesh_topologies(out)


class TestNetworkParsedBack:
    """``io.parse_network1d`` is the read counterpart of the branch-layer writer (#1752)."""

    def test_network_round_trips_through_the_parser(self, tmp_path):
        """A written branch layer parses back with its geometry, ids, counts and lengths."""
        out = tmp_path / "net.nc"
        source = _network()
        _dataset().io.to_file(out, network=source)
        back = _parsed(out)
        assert back is not None, "the branch layer must parse back"
        assert list(back.branch_ids) == list(source.branch_ids), back.branch_ids
        np.testing.assert_allclose(back.geom_x, source.geom_x)
        np.testing.assert_allclose(back.geom_y, source.geom_y)
        np.testing.assert_array_equal(
            back.vertices_per_branch, source.vertices_per_branch
        )
        np.testing.assert_allclose(back.edge_length, source.edge_length)

    def test_the_parsed_network_carries_the_crs_the_writer_wrote(self, tmp_path):
        """The writer emits a ``crs`` variable, so its counterpart must read it back.

        Losing it hands a driver a branch layer with no CRS inside a dataset that has one, and
        ``Network.to_geodataframe()`` -- the user-facing view of the layer -- comes back
        unprojected.
        """
        out = tmp_path / "net_crs.nc"
        ds = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=CRS.from_epsg(28992).to_wkt(),
        )
        ds.io.to_file(out, network=_network())
        back = _parsed(out)
        assert back is not None, "the branch layer must parse back"
        assert back.crs is not None, "the parsed network lost the CRS the file declares"
        assert back.crs.to_epsg() == 28992, back.crs
        assert back.to_geodataframe().crs.to_epsg() == 28992

    def test_a_file_without_a_branch_layer_parses_to_none(self, tmp_path):
        """A plain mesh1d file carries no branch layer, so the parser answers ``None``."""
        out = tmp_path / "plain.nc"
        _dataset().io.to_file(out)
        assert _parsed(out) is None

    def test_integer_branch_ids_parse_back_as_numbers(self, tmp_path):
        """Integer ids take the numeric read arm, not the string one, and stay integers.

        The writer stores integer ids as an ``Int64`` array and strings as a string array, and
        the two need different GDAL reads: ``ReadAsArray`` rejects a string buffer, so the
        parser branches on the declared data-type class. With only string ids exercised, the
        numeric arm never ran.
        """
        out = tmp_path / "net_intids.nc"
        _dataset().io.to_file(out, network=_network(branch_ids=(7, 9)))
        back = _parsed(out)
        assert back is not None, "the branch layer must parse back"
        assert [int(value) for value in back.branch_ids] == [7, 9], back.branch_ids

    def test_a_layer_without_edge_length_parses_to_a_none_length(self, tmp_path):
        """``edge_length`` is optional: a layer declaring none parses to ``None``, not zeros."""
        out = tmp_path / "net_nolength.nc"
        _dataset().io.to_file(out, network=_network(edge_length=None))
        back = _parsed(out)
        assert back is not None, "the branch layer must parse back"
        assert back.edge_length is None, back.edge_length

    def test_a_layer_without_branch_ids_is_numbered_positionally(self):
        """A branch layer declaring no ids gets ``0..n-1``, so branch order still resolves.

        Only reachable from a group pyramids did not write -- its own writer always emits
        ``network1d_branch_id`` -- so this builds the layer by hand, the way a driver reading
        a third-party 1D file hands one over.
        """
        back = parse_network1d(_branch_layer_without("branch_id"), "network1d")
        assert back is not None, "geometry and counts alone are enough to parse"
        assert list(back.branch_ids) == [0, 1], back.branch_ids
        assert back.n_branch == 2, back.n_branch

    def test_a_hand_built_layer_keeps_its_declared_ids(self):
        """The same hand-built layer *with* ids keeps them, so the fallback is not a default.

        Guards the positional numbering against becoming unconditional: an inverted
        ``ids_arr is None`` check would still pass the test above on its own.
        """
        back = parse_network1d(_branch_layer_without(), "network1d")
        assert back is not None, "the hand-built layer must parse"
        assert [int(value) for value in back.branch_ids] == [7, 9], back.branch_ids
        np.testing.assert_allclose(back.edge_length, np.array([2.0, 2.0]))


class TestNetworkCrsScan:
    """``io._network_crs_wkt`` scans a branch layer's CRS-candidate variables (#1752).

    Pyramids' own writer emits exactly one of the three candidate names (``crs``), so the other
    two -- and the CF ``grid_mapping_name`` arm -- are only reachable from a file pyramids did
    not write. Each layer is therefore built by hand, the way a driver reading a third-party 1D
    file hands one over.
    """

    @pytest.mark.parametrize(
        "candidate", ["projected_coordinate_system", "crs", "spatial_ref"]
    )
    def test_every_candidate_variable_name_is_scanned(self, candidate):
        """All three candidate names resolve the CRS, not only the one the writer emits.

        Args:
            candidate: A CRS-variable name from the scan order.
        """
        wkt = CRS.from_epsg(28992).to_wkt()
        back = parse_network1d(
            _branch_layer_with_crs_vars((candidate, {"crs_wkt": wkt})), "network1d"
        )
        assert back is not None, "the hand-built layer must parse"
        assert back.crs is not None, f"{candidate!r} was not scanned for a CRS"
        assert back.crs.to_epsg() == 28992, back.crs

    def test_a_candidate_without_a_crs_signal_does_not_stop_the_scan(self):
        """A candidate variable carrying no CRS signal must be skipped, not end the search.

        ``_crs_wkt_from_grid_mapping_attrs`` answers ``matched=False`` for such a variable, and
        the loop has to keep going: a file with an attribute-less ``projected_coordinate_system``
        placeholder ahead of a real ``crs`` would otherwise parse CRS-less.
        """
        wkt = CRS.from_epsg(28992).to_wkt()
        back = parse_network1d(
            _branch_layer_with_crs_vars(
                ("projected_coordinate_system", {"long_name": "no crs signal here"}),
                ("crs", {"crs_wkt": wkt}),
            ),
            "network1d",
        )
        assert back is not None, "the hand-built layer must parse"
        assert back.crs is not None, "an unmatched candidate stopped the scan early"
        assert back.crs.to_epsg() == 28992, back.crs

    def test_a_layer_whose_only_candidate_has_no_crs_signal_parses_crs_less(self):
        """With no candidate carrying a CRS signal the scan answers ``None``, not a guess."""
        back = parse_network1d(
            _branch_layer_with_crs_vars(("crs", {"long_name": "no crs signal here"})),
            "network1d",
        )
        assert back is not None, "the hand-built layer must parse"
        assert back.crs is None, back.crs

    def test_a_cf_grid_mapping_without_a_stored_wkt_is_honoured(self):
        """A CF ``grid_mapping_name`` with no stored WKT is converted, not ignored.

        This is the arm the scan gained by routing through
        ``_crs_wkt_from_grid_mapping_attrs``: a CF-conformant file may declare the projection
        only through ``grid_mapping_name`` plus its parameters.
        """
        back = parse_network1d(
            _branch_layer_with_crs_vars(
                (
                    "crs",
                    {
                        "grid_mapping_name": "transverse_mercator",
                        "longitude_of_central_meridian": 5.38763888888889,
                        "latitude_of_projection_origin": 52.1561605555556,
                        "scale_factor_at_central_meridian": 0.9999079,
                        "false_easting": 155000.0,
                        "false_northing": 463000.0,
                    },
                )
            ),
            "network1d",
        )
        assert back is not None, "the hand-built layer must parse"
        assert back.crs is not None, "the CF grid mapping was not converted to a CRS"
        assert back.crs.is_projected, back.crs
        operation = back.crs.coordinate_operation
        assert operation is not None, "the converted CRS declares no projection method"
        assert operation.method_name == "Transverse Mercator", operation.method_name
        params = {param.name: param.value for param in operation.params}
        assert params["False easting"] == 155000.0, params


class TestDatasetCarriesItsNetwork:
    """``MeshDataset`` holds the branch layer so a write does not need it re-supplied (#1752)."""

    def test_a_carried_network_is_exposed(self):
        """The constructor takes a network and the property hands it back."""
        net = _network()
        ds = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=None,
            network=net,
        )
        assert ds.network is net

    def test_no_network_is_none(self):
        """A dataset built without one answers ``None``."""
        assert _dataset().network is None

    def test_a_carried_network_on_a_2d_mesh_is_rejected(self, tmp_path):
        """A carried network is validated like an explicit one, not passed to the 1D writer.

        The mesh-type guard reads the argument, so without this a dataset that *carries* a
        network over a 2-D mesh skipped validation and reached the 1D writer, which then fails
        somewhere deeper and less legibly.
        """
        out = tmp_path / "bad.nc"
        surface = make_two_triangle_ds()
        carried = MeshDataset(
            mesh=surface.mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=None,
            network=_network(),
        )
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            carried.io.to_file(out)
        assert not out.exists(), "a rejected write must not leave a file"

    def test_a_carried_network_is_written_without_being_passed_again(self, tmp_path):
        """``io.to_file`` uses the carried network, so a read -> write keeps network1d.

        The mesh topology's *name* is not asserted: a dataset built without a
        ``topology_info`` falls back to the 2-D default name whatever its mesh class, which is
        a separate pre-existing wart. What matters here is that the branch layer was written
        without the caller passing it again.
        """
        out = tmp_path / "carried.nc"
        base = _dataset()
        carried = MeshDataset(
            mesh=base.mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=base.crs_wkt,
            network=_network(),
        )
        carried.io.to_file(out)
        topos = mesh_topologies(out)
        assert topos.get("network1d") == 1, topos
        assert len(topos) == 2, topos

    @pytest.mark.parametrize(
        "derive",
        [
            pytest.param(lambda ds: ds.copy(), id="copy"),
            pytest.param(
                lambda ds: ds.set_global_attribute("title", "run 1"), id="set_attribute"
            ),
            pytest.param(
                lambda ds: ds.delete_global_attribute("title"), id="delete_attribute"
            ),
            pytest.param(
                lambda ds: ds.variables.with_variable(
                    "h", np.array([1.0, 2.0]), location="edge"
                ),
                id="with_variable",
            ),
        ],
    )
    def test_a_derivation_carries_the_network_forward(self, derive):
        """Deriving a new dataset keeps the branch layer, which is the property's contract.

        Every derivation rebuilds the dataset through the constructor, so each one has to pass
        ``network=`` along or the branch layer is silently dropped and the derived dataset can
        no longer write its own ``network1d``.

        Args:
            derive: A callable taking the carrying dataset and returning a derived one.
        """
        net = _network()
        carried = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={"title": "run 0"},
            crs_wkt=None,
            network=net,
        )
        assert derive(carried).network is net, "the derivation dropped the branch layer"

    def test_to_bytes_writes_the_carried_network_like_to_file(self, tmp_path):
        """The two serialisers of one dataset must not disagree about the branch layer.

        ``io.to_bytes`` is documented as the in-memory counterpart of ``io.to_file``, so a
        caller who uploads a 1D model to object storage must not silently ship a file missing
        its ``network1d`` while writing the same dataset to disk keeps it.
        """
        carried = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=None,
            network=_network(),
        )
        on_disk = tmp_path / "file.nc"
        carried.io.to_file(on_disk)
        from_bytes = tmp_path / "bytes.nc"
        from_bytes.write_bytes(carried.io.to_bytes())
        assert mesh_topologies(from_bytes) == mesh_topologies(on_disk), (
            "to_bytes and to_file disagree about the carried network"
        )
        assert "network1d" in mesh_topologies(from_bytes)

    def test_to_bytes_rejects_a_carried_network_on_a_2d_mesh(self):
        """``to_bytes`` resolves the network, so it must reject what ``to_file`` rejects.

        The mesh-type guard lives in the shared resolution step, but each serialiser reaches it
        on its own call. ``to_bytes`` previously wrote no network at all, so it could not have
        raised here; now that it resolves one, a carried network over a 2-D mesh has to be
        refused from this entry point too rather than reaching the 1D writer.
        """
        carried = MeshDataset(
            mesh=make_two_triangle_ds().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=None,
            network=_network(),
        )
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            carried.io.to_bytes()

    def test_an_explicit_network_wins_over_the_carried_one(self, tmp_path):
        """``network=`` overrides the carried layer rather than being merged or ignored.

        The fallback to the carried network must not shadow the caller's argument: a workflow
        that reads a model and writes it back with a *revised* branch layer has to get the
        revision on disk, not the layer that came off the original file.
        """
        out = tmp_path / "explicit.nc"
        base = _dataset()
        carried = MeshDataset(
            mesh=base.mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=base.crs_wkt,
            network=_network(branch_ids=("A", "B")),
        )
        carried.io.to_file(out, network=_network(branch_ids=("X", "Y")))
        assert list(_parsed(out).branch_ids) == ["X", "Y"], _parsed(out).branch_ids

    def test_reprojecting_passes_an_undeclared_edge_length_through_as_none(self):
        """A branch layer declaring no length must still declare none after reprojection.

        ``edge_length`` is optional, and the reprojection rebuilds the ``Network`` field by
        field. Synthesising a length from the reprojected geometry would invent a declaration
        the source file never made, so the absent case has to survive as ``None``.
        """
        carried = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=CRS.from_epsg(4326).to_wkt(),
            network=_network(edge_length=None),
        )
        result = carried.spatial.to_crs(3857)
        assert result.network is not None, "reprojection dropped the branch layer"
        assert result.network.edge_length is None, result.network.edge_length

    @pytest.mark.parametrize("reserved", ["ugrid", "netcdf", "UGRID", "  UGRID  "])
    def test_the_built_in_writer_named_explicitly_still_writes_the_network(
        self, tmp_path, reserved
    ):
        """``driver="ugrid"`` names the built-in writer, so it must behave like no driver.

        The reserved names route back to ``_write_ugrid_netcdf``; routing past the network
        resolution dropped the branch layer on the one write path the #1752 fix did not cover.
        The recognition is ``driver.strip().lower()``, so a padded name has to be accepted too
        -- it is the only input class that exercises the ``strip()``.

        Args:
            reserved: A reserved driver name: plain, differently cased, and padded.
        """
        carried = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=None,
            network=_network(),
        )
        bare = tmp_path / "bare.nc"
        named = tmp_path / "named.nc"
        carried.io.to_file(bare)
        carried.io.to_file(named, driver=reserved)
        assert mesh_topologies(named) == mesh_topologies(bare), (
            f"driver={reserved!r} dropped the carried branch layer"
        )

    @pytest.mark.parametrize("explicit", [True, False])
    def test_the_built_in_writer_named_explicitly_still_rejects_a_2d_mesh(
        self, tmp_path, explicit
    ):
        """The reserved-name route resolves the network, so it must refuse a 2-D mesh too.

        ``driver="ugrid"`` now reaches ``_resolve_write_network``, which carries the mesh-type
        guard. Both ways in have to be refused there -- an explicit ``network=`` (which the
        third-party refusal deliberately lets past for a reserved name) and a carried one --
        rather than reaching the 1D writer, which fails deeper and far less legibly.

        Args:
            explicit: Pass the network as ``network=`` when True, carry it on the dataset when
                False.
        """
        surface = make_two_triangle_ds()
        out = tmp_path / "bad.nc"
        if explicit:
            dataset, kwargs = surface, {"network": _network()}
        else:
            dataset, kwargs = (
                MeshDataset(
                    mesh=surface.mesh,
                    data_variables={},
                    global_attributes={},
                    crs_wkt=None,
                    network=_network(),
                ),
                {},
            )
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            dataset.io.to_file(out, driver="ugrid", **kwargs)
        assert not out.exists(), "a rejected write must not leave a file"

    def test_an_explicit_network_is_allowed_with_the_built_in_writer_named(
        self, tmp_path
    ):
        """``network=`` with ``driver="ugrid"`` is not a contradiction, so it must not raise.

        The refusal said ``network=`` "writes the combined 1D model through the built-in UGRID
        writer and is valid only without ``driver``" -- while ``driver="ugrid"`` *is* that
        writer, so the message contradicted itself.
        """
        out = tmp_path / "explicit.nc"
        _dataset().io.to_file(out, driver="ugrid", network=_network())
        assert "network1d" in mesh_topologies(out)

    def test_reprojecting_carries_the_network_and_transforms_its_geometry(self):
        """Reprojecting must move the branch geometry with the mesh, not drop or strand it.

        Carrying the network untouched would be worse than dropping it: ``Network._crs``
        describes the vertex coordinates, so an unreprojected branch layer would sit in the old
        CRS inside a dataset that claims the new one. The declared ``edge_length`` is a physical
        per-branch length rather than a coordinate, so it travels unchanged.
        """
        net = _network()
        carried = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=CRS.from_epsg(4326).to_wkt(),
            network=net,
        )
        result = carried.spatial.to_crs(3857)
        assert result.network is not None, "reprojection dropped the branch layer"
        assert result.network.geom_x[1] != pytest.approx(net.geom_x[1]), (
            "the branch geometry was carried unreprojected"
        )
        assert result.network.crs.to_epsg() == 3857
        assert result.network.edge_length == pytest.approx(net.edge_length)

    def test_attaching_data_carries_the_network_forward(self, tmp_path, registered):
        """``attach_data`` rebuilds the dataset too, so it must keep the branch layer as well.

        The fourth derivation, and the one a 1D workflow actually hits: read the model, attach
        a results file, write it back. Dropping the network here would lose ``network1d`` on
        exactly that round trip.
        """
        registered(_AttachNodeResultsDriver())
        results = tmp_path / "run.res"
        results.write_bytes(b"")
        net = _network()
        carried = MeshDataset(
            mesh=_dataset().mesh,
            data_variables={},
            global_attributes={},
            crs_wkt=None,
            network=net,
        )
        attached = carried.variables.attach_data(results, driver="attach1dres")
        assert "discharge" in attached.variable_names, attached.variable_names
        assert attached.network is net, "attach_data dropped the branch layer"


class TestCombined1dWrite:
    """``MeshDataset.io.to_file(path, network=...)`` writes both 1D topologies (#1739)."""

    def test_only_mesh1d_without_network(self, tmp_path):
        """Baseline: without a network, only the mesh1d topology is written (the old gap)."""
        out = tmp_path / "disc_only.nc"
        _dataset().io.to_file(out)
        assert mesh_topologies(out) == {"mesh1d": 1}, mesh_topologies(out)

    def test_both_topologies_with_network(self, tmp_path):
        """With ``network=``, both ``mesh1d`` and ``network1d`` land in one file."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("network1d") == 1, topos

    def test_mesh1d_links_to_network_via_coordinate_space(self, tmp_path):
        """The ``mesh1d`` topology references the branch layer through ``coordinate_space``."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        assert md_attrs(out, "mesh1d").get("coordinate_space") == "network1d"

    def test_branch_layer_present(self, tmp_path):
        """The network1d branch geometry + ids survive the combined write."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        names = mdarray_names(out)
        assert "network1d_geom_x" in names, names
        assert "network1d_branch_id" in names, names

    def test_single_crs_variable(self, tmp_path):
        """One shared ``crs`` variable is written, not one per topology."""
        out = tmp_path / "model.nc"
        _dataset().io.to_file(out, network=_network())
        assert "crs" in mdarray_names(out)

    def test_network_on_2d_dataset_raises(self, tmp_path):
        """Passing ``network=`` for a 2-D dataset is rejected with a ``TypeError``."""
        out = tmp_path / "bad.nc"
        surface_ds, net = make_two_triangle_ds(), _network()
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            surface_ds.io.to_file(out, network=net)

    def test_network_on_2d_dataset_leaves_an_existing_file_intact(self, tmp_path):
        """The rejected 2-D ``network=`` write must not truncate a file already at ``path``."""
        out = tmp_path / "existing.nc"
        out.write_bytes(b"original payload")
        surface_ds, net = make_two_triangle_ds(), _network()
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            surface_ds.io.to_file(out, network=net)
        assert out.read_bytes() == b"original payload", (
            "rejected write truncated the file"
        )

    def test_network_on_2d_dataset_creates_no_stray_file(self, tmp_path):
        """The rejected 2-D ``network=`` write must not create a file at ``path``."""
        out = tmp_path / "absent.nc"
        surface_ds, net = make_two_triangle_ds(), _network()
        with pytest.raises(TypeError, match="only valid for a 1D dataset"):
            surface_ds.io.to_file(out, network=net)
        assert not out.exists(), "rejected write left a stray file"

    def test_network_with_a_third_party_driver_raises(self, tmp_path):
        """``network=`` with a *third-party* driver is rejected, not silently ignored.

        A third-party driver owns its own serialisation, so core cannot write a branch layer
        into its format; it reads ``dataset.network`` itself if it supports one. A reserved
        name is the opposite case -- that is the built-in writer, and it does accept one.
        """
        out = tmp_path / "bad.nc"
        ds, net = _dataset(), _network()
        with pytest.raises(TypeError, match="cannot be combined with"):
            ds.io.to_file(out, driver="selafin", network=net)

    def test_primitive_write_ugrid_1d_model(self, tmp_path):
        """The ``io.write_ugrid_1d_model`` primitive writes both topologies directly."""
        from osgeo import gdal

        from pyramids.netcdf.ugrid.io import write_ugrid_1d_model
        from pyramids.netcdf.ugrid.mesh1d import Mesh1d

        mesh1d = Mesh1d.from_arrays(
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([[0, 1], [1, 2]]),
        )
        out = tmp_path / "prim.nc"
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(out))
        write_ugrid_1d_model(ds.GetRootGroup(), mesh1d, _network())
        ds = None
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("network1d") == 1, topos

    def test_standalone_network_writes_its_own_crs(self, tmp_path):
        """A standalone ``write_ugrid_network1d`` with a CRS emits its own ``crs`` variable."""
        from osgeo import gdal
        from pyproj import CRS

        from pyramids.netcdf.ugrid.io import write_ugrid_network1d

        out = tmp_path / "net.nc"
        drv = gdal.GetDriverByName("netCDF")
        ds = drv.CreateMultiDimensional(str(out))
        write_ugrid_network1d(
            ds.GetRootGroup(), _network(), crs_wkt=CRS.from_epsg(4326).to_wkt()
        )
        ds = None
        assert "crs" in mdarray_names(out), mdarray_names(out)
