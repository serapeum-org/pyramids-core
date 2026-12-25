"""Cross-model CLI payload parity (#1973).

The same verb must emit a comparable JSON shape whether it runs on a raster or a mesh, so a
script that parses one does not break on the other. Before this was fixed, ``mesh domain-area
--json`` lacked the ``unit`` key the raster side emits, so ``result["unit"]`` crashed on a
mesh.

Some differences are *legitimate* and are excluded from the equality here, each with its
reason:

* ``band`` — a raster concept; a mesh has no bands, so it is raster-only by design.
* ``histogram`` — the raster side is one object (``bins``/``counts``/``ranges``) while the
  mesh side is a record table (``bin_left``/``bin_right``/``count``); two different, equally
  valid shapes for the same idea. Documented as model-specific, not unified.
* ``footprint`` — the raster side emits many polygons as GeoJSON; the mesh side emits one
  dissolved outline. Different by design; only the geographic-CRS area guard is shared.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

# Keys that are legitimately model-specific and so excluded from the raster/mesh key-set
# equality (see the module docstring for why each is here).
RASTER_ONLY = {"band"}

_GEO = GeoReference(top_left_corner=(0, 8), cell_size=1.0, epsg=4326)
_NODE_X = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
_NODE_Y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
_FACES = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])


@pytest.fixture
def raster_file(tmp_path) -> str:
    """An 8x8 float32 ramp on EPSG:4326 with one no-data gap at (0, 0)."""
    arr = np.arange(64, dtype="float32").reshape(8, 8)
    arr[0, 0] = -9999.0
    path = str(tmp_path / "ras.tif")
    Dataset.from_array(arr, no_data_value=-9999.0, geo_ref=_GEO).io.to_file(path)
    return path


@pytest.fixture
def mesh_file(tmp_path) -> str:
    """A written four-face strip mesh carrying a face variable ``v``."""
    path = str(tmp_path / "mesh.nc")
    MeshDataset.from_arrays(
        node_x=_NODE_X,
        node_y=_NODE_Y,
        face_node_connectivity=_FACES,
        data={"v": np.array([1.0, 2.0, 3.0, 4.0])},
        data_locations={"v": "face"},
    ).io.to_file(path)
    return path


def _json_out(argv, capsys) -> dict:
    """Run ``argv`` through the CLI and return its parsed JSON stdout."""
    assert main(argv) == 0, f"{argv} should exit 0"
    return json.loads(capsys.readouterr().out)


class TestDomainAreaParity:
    """``domain-area`` emits the same key set on raster and mesh (minus raster-only keys)."""

    def test_shared_json_keys_match(self, raster_file, mesh_file, capsys):
        """The raster and mesh key sets agree once the raster-only ``band`` is excluded."""
        raster = _json_out(["raster", "domain-area", raster_file, "--json"], capsys)
        mesh = _json_out(
            ["mesh", "analysis", "domain-area", mesh_file, "--json"], capsys
        )
        assert set(raster) - RASTER_ONLY == set(mesh), (
            f"shared keys diverge: raster={set(raster)}, mesh={set(mesh)}"
        )

    def test_mesh_gains_unit(self, mesh_file, capsys):
        """The mesh payload now carries ``unit`` (the key whose absence was the bug)."""
        mesh = _json_out(
            ["mesh", "analysis", "domain-area", mesh_file, "--json"], capsys
        )
        assert "unit" in mesh, (
            "mesh domain-area must emit the same `unit` key as raster"
        )


class TestCountDomainCellsParity:
    """``count-domain-cells`` emits the same key set on raster and mesh (minus raster-only)."""

    def test_shared_json_keys_match(self, raster_file, mesh_file, capsys):
        """Raster ``{band, count}`` and mesh ``{count}`` agree once ``band`` is excluded."""
        raster = _json_out(
            ["raster", "count-domain-cells", raster_file, "--json"], capsys
        )
        mesh = _json_out(
            ["mesh", "analysis", "count-domain-cells", mesh_file, "--json"], capsys
        )
        assert set(raster) - RASTER_ONLY == set(mesh), (
            f"shared keys diverge: raster={set(raster)}, mesh={set(mesh)}"
        )


class TestModelSpecificAreExcludedDeliberately:
    """Pin the documented, legitimate shape differences so they are not 'fixed' by accident."""

    def test_histogram_shapes_are_model_specific(self, raster_file, mesh_file, capsys):
        """Raster histogram is one object; mesh histogram is a record table — by design."""
        raster = _json_out(
            ["raster", "histogram", raster_file, "--bins", "4", "--json"], capsys
        )
        mesh = _json_out(
            ["mesh", "analysis", "histogram", mesh_file, "--bins", "4", "--json"],
            capsys,
        )
        assert isinstance(raster, dict), "raster histogram stays a single object"
        assert "counts" in raster, "raster histogram object carries a counts array"
        assert isinstance(mesh, list), "mesh histogram stays a record table"
        assert "bin_left" in mesh[0], "mesh histogram records carry bin_left"
