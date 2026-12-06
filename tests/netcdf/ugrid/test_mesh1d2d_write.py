"""#1738: write a coupled ``Mesh1d2d`` to UGRID NetCDF.

``Mesh1d2d`` could be read (``read_file``, #1701) but not written. ``to_file`` must now emit
the ``mesh1d`` discretisation, the ``mesh2d`` surface, and a ``mesh_topology_contact``
variable holding the ``(n_contact, 2)`` 1D-node / 2D-face index table, into one file. The
built-in reader is 2D-only, so these assert the written structure through GDAL's
multidimensional API.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from pyramids.netcdf.ugrid.connectivity import Connectivity
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.mesh1d import Mesh1d
from pyramids.netcdf.ugrid.mesh1d2d import Mesh1d2d
from tests.netcdf.ugrid.conftest import (
    md_attrs,
    mdarray_names,
    mesh_topologies,
    read_mdarray,
    read_string_mdarray,
    two_triangle_mesh,
)

pytestmark = pytest.mark.core


def _coupled(crs=4326, contact_ids=None) -> Mesh1d2d:
    """A 3-node chain coupled to a 2-face surface by two contacts."""
    chain = Mesh1d.from_arrays(
        np.array([0.0, 1.0, 2.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([[0, 1], [1, 2]]),
    )
    surface = two_triangle_mesh()
    return Mesh1d2d(
        mesh1d=chain,
        mesh2d=surface,
        contact_1d_node=np.array([0, 2]),
        contact_2d_face=np.array([0, 1]),
        contact_ids=contact_ids,
        crs=crs,
    )


class TestMesh1d2dToFile:
    """Tests for ``Mesh1d2d.to_file`` (#1738)."""

    def test_to_file_writes_a_file(self, tmp_path):
        """``to_file`` produces a NetCDF file."""
        out = tmp_path / "coupled.nc"
        _coupled().to_file(out)
        assert out.exists(), "Mesh1d2d.to_file must produce a file"

    def test_both_topologies_present(self, tmp_path):
        """The file carries a 1D ``mesh1d`` and a 2D ``mesh2d`` topology."""
        out = tmp_path / "coupled.nc"
        _coupled().to_file(out)
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("mesh2d") == 2, topos

    def test_contact_variable_round_trips(self, tmp_path):
        """A ``mesh_topology_contact`` variable holds the (n_contact, 2) 1D/2D index table."""
        out = tmp_path / "coupled.nc"
        _coupled().to_file(out)
        attrs = md_attrs(out, "link1d2d")
        assert attrs.get("cf_role") == "mesh_topology_contact", attrs
        assert attrs.get("contact") == "mesh1d: node mesh2d: face", attrs
        table = read_mdarray(out, "link1d2d")
        assert table.shape == (2, 2), table.shape
        np.testing.assert_array_equal(table, np.array([[0, 0], [2, 1]]))

    @pytest.mark.parametrize(
        "contact_ids",
        [
            pytest.param(np.array(["L1", "L2"]), id="string_ids"),
            pytest.param(np.array([10, 20]), id="integer_ids"),
        ],
    )
    def test_the_contact_variable_points_at_its_ids_variable(
        self, tmp_path, contact_ids
    ):
        """``link1d2d`` carries a ``contact_ids`` attribute naming the ids variable (#1751).

        How the UGRID contacts convention makes ids discoverable: a reader finds them by the
        pointer attribute on the contact variable, not by guessing the name. Both independent
        Deltares writers (HYDROLIB-core, delft3dfmpy) emit exactly this attribute, so a file
        without it reads back with no ids even when the ids array is present.

        Both id dtypes are checked because the ids array itself is written by two different
        arms (an ``Int64`` array or a string one) while the pointer is written once before
        them: the pointer must name a variable that exists either way.

        Args:
            contact_ids: The per-contact identifiers the model carries.
        """
        out = tmp_path / "coupled_ids.nc"
        _coupled(contact_ids=contact_ids).to_file(out)
        attrs = md_attrs(out, "link1d2d")
        assert attrs.get("contact_ids") == "link1d2d_ids", attrs
        assert attrs["contact_ids"] in mdarray_names(out), (
            f"the pointer must name a variable the file carries: {mdarray_names(out)}"
        )

    def test_no_ids_means_no_pointer_attribute(self, tmp_path):
        """A model with no contact ids writes neither the array nor the pointer."""
        out = tmp_path / "coupled_noids.nc"
        _coupled(contact_ids=None).to_file(out)
        assert "contact_ids" not in md_attrs(out, "link1d2d")

    def test_contact_ids_round_trip_when_given(self, tmp_path):
        """Per-contact ids are serialised as ``link1d2d_ids`` when the model carries them."""
        out = tmp_path / "coupled_ids.nc"
        _coupled(contact_ids=np.array([10, 20])).to_file(out)
        np.testing.assert_array_equal(
            read_mdarray(out, "link1d2d_ids"), np.array([10, 20])
        )

    def test_no_contact_ids_writes_no_id_variable(self, tmp_path):
        """A model without contact ids writes no ``link1d2d_ids`` variable."""
        out = tmp_path / "coupled_noids.nc"
        _coupled(contact_ids=None).to_file(out)
        assert "link1d2d_ids" not in mdarray_names(out)

    def test_string_contact_ids_round_trip(self, tmp_path):
        """String contact ids are written as a string array, not coerced to integers."""
        out = tmp_path / "coupled_strids.nc"
        _coupled(contact_ids=np.array(["c0", "c1"])).to_file(out)
        assert read_string_mdarray(out, "link1d2d_ids") == ["c0", "c1"]

    def test_crs_written_once(self, tmp_path):
        """A single ``crs`` grid-mapping variable is written for the coupled model."""
        out = tmp_path / "coupled.nc"
        _coupled(crs=4326).to_file(out)
        names = mdarray_names(out)
        assert "crs" in names, names
        attrs = md_attrs(out, "crs")
        assert "grid_mapping_name" in attrs, attrs

    def test_crs_less_model_writes_no_crs(self, tmp_path):
        """A CRS-less coupled model still writes both topologies and no ``crs`` variable."""
        out = tmp_path / "coupled_nocrs.nc"
        _coupled(crs=None).to_file(out)
        topos = mesh_topologies(out)
        assert topos.get("mesh1d") == 1, topos
        assert topos.get("mesh2d") == 2, topos
        assert "crs" not in mdarray_names(out)

    def test_to_file_emits_no_deprecation_warning(self, tmp_path):
        """Writing a coupled model does not route through any deprecated path."""
        out = tmp_path / "coupled.nc"
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            _coupled().to_file(out)
