"""End-to-end test of the mesh kerchunk methods against the installed `pyramids-lazy` (#1856).

Marked `lazy`, so it runs only in the `e2e` environment, through the `mesh_lazy` row of `tests.yml`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.lazy


@pytest.fixture
def runs(tmp_path) -> list[str]:
    """Two files on one topology: a padded triangle beside a quad, three steps in each."""
    paths = []
    for run in range(2):
        path = str(tmp_path / f"run{run}.nc")
        MeshDataset.from_arrays(
            node_x=np.array([0.0, 1.0, 1.0, 0.0, 2.0]),
            node_y=np.array([0.0, 0.0, 1.0, 1.0, 0.0]),
            face_node_connectivity=np.array([[0, 1, 2, 3], [1, 4, 2, -1]]),
            data={"depth": np.arange(6.0).reshape(3, 2) + 100 * run},
        ).io.to_file(path)
        paths.append(path)
    return paths


def _read(refs: dict, name: str) -> np.ndarray:
    """Resolve one uncompressed variable of a manifest, following its byte ranges.

    Args:
        refs: The manifest's `refs` mapping.
        name: The variable to read.

    Returns:
        np.ndarray: The values the references point at.
    """
    meta = json.loads(refs[f"{name}/.zarray"])
    values = np.empty(meta["shape"], dtype=meta["dtype"])
    for key, ref in refs.items():
        variable, _, chunk = key.partition("/")
        if variable == name and not chunk.startswith("."):
            path, offset, length = ref
            with open(path, "rb") as stream:
                stream.seek(offset)
                block = np.frombuffer(stream.read(length), dtype=meta["dtype"])
            start = [
                int(i) * n
                for i, n in zip(chunk.split("."), meta["chunks"], strict=True)
            ]
            window = tuple(
                slice(s, s + n) for s, n in zip(start, meta["chunks"], strict=True)
            )
            values[window] = block.reshape(meta["chunks"])
    return values


class TestKerchunkAgainstTheRealBackend:
    """The manifests point at the bytes the mesh was written with."""

    def test_the_references_resolve_to_the_same_arrays(self, runs, tmp_path):
        """The data and the padded connectivity both read back through the byte ranges."""
        mesh = MeshDataset.read_file(runs[1])
        output = tmp_path / "refs.json"
        refs = mesh.io.to_kerchunk(output, inline_threshold=0)["refs"]
        assert json.loads(output.read_text())["refs"] == refs
        assert _read(refs, "depth").tolist() == mesh["depth"].data.tolist()
        assert _read(refs, "mesh2d_face_nodes").tolist() == [
            [0, 1, 2, 3],
            [1, 4, 2, -999],
        ]
        assert json.loads(refs["mesh2d_face_nodes/.zarray"])["fill_value"] == -999

    def test_combining_stacks_time_and_keeps_one_topology(self, runs, tmp_path):
        """The data grows along time; the nodes do not."""
        mesh = MeshDataset.read_file(runs[0])
        refs = mesh.io.combine_kerchunk(
            runs, tmp_path / "all.json", inline_threshold=0
        )["refs"]
        assert _read(refs, "depth")[:, 0].tolist() == [0, 2, 4, 100, 102, 104]
        assert json.loads(refs["mesh2d_node_x/.zarray"])["shape"] == [5]
