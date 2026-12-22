"""`mesh.io.to_kerchunk` and `mesh.io.combine_kerchunk`: what core hands the backend (#1856).

The backend is a plugin, so it is replaced here. `test_kerchunk_lazy_e2e.py` drives the real one.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.netcdf.ugrid.engines import io as mesh_io

pytestmark = pytest.mark.core

#: The committed UGRID fixture, which is a classic (`CDF`) file.
CLASSIC = "tests/data/netcdf/ugrid/ugrid.nc"


class _Backend:
    """Records the calls a kerchunk backend would receive."""

    def __init__(self):
        self.calls = []

    def to_kerchunk(self, source, output_path, **options):
        """Record a single-file request."""
        self.calls.append((source, output_path, options))
        return {"refs": {}}

    def combine_kerchunk(self, paths, output_path, **options):
        """Record a multi-file request."""
        self.calls.append((paths, output_path, options))
        return {"refs": {}}


@pytest.fixture
def backend(monkeypatch) -> _Backend:
    """Stand in for the installed `pyramids-lazy` backend."""
    stub = _Backend()
    monkeypatch.setattr(mesh_io, "require_compute_backend", lambda: stub)
    return stub


@pytest.fixture
def built() -> MeshDataset:
    """Two triangles with one value each, built in memory."""
    return MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"depth": np.array([1.0, 2.0])},
    )


@pytest.fixture
def on_disk(built, tmp_path) -> MeshDataset:
    """The same mesh read back from the NetCDF-4 file it was written to."""
    path = tmp_path / "mesh.nc"
    built.io.to_file(path)
    return MeshDataset.read_file(path)


class TestToKerchunk:
    """The source file is what gets indexed."""

    def test_the_source_file_and_options_are_forwarded(self, on_disk, backend):
        """The defaults are the ones `NetCDFBase.to_kerchunk` uses."""
        assert on_disk.io.to_kerchunk("refs.json") == {"refs": {}}
        on_disk.io.to_kerchunk("refs.json", inline_threshold=0, vlen_encode="null")
        assert backend.calls == [
            (
                on_disk.file_name,
                "refs.json",
                {"inline_threshold": 500, "vlen_encode": "embed"},
            ),
            (
                on_disk.file_name,
                "refs.json",
                {"inline_threshold": 0, "vlen_encode": "null"},
            ),
        ]

    def test_a_mesh_built_in_memory_is_refused(self, built, backend):
        """A manifest needs a file to point into."""
        with pytest.raises(ValueError, match="_file_name"):
            built.io.to_kerchunk("refs.json")
        assert backend.calls == []

    def test_a_mesh_joined_from_two_files_is_refused(self, on_disk, tmp_path, backend):
        """Indexing one of the files would leave out the other without a word."""
        other = tmp_path / "other.nc"
        on_disk.io.to_file(other)
        joined = on_disk.merge(MeshDataset.read_file(other), compat="override")
        with pytest.raises(ValueError, match="combine_kerchunk"):
            joined.io.to_kerchunk("refs.json")
        assert backend.calls == []

    def test_a_classic_file_is_refused(self, backend):
        """The backend would only say `file signature not found`."""
        mesh = MeshDataset.read_file(CLASSIC)
        with pytest.raises(ValueError, match="classic NetCDF.*ugrid.nc"):
            mesh.io.to_kerchunk("refs.json")
        assert backend.calls == []

    def test_a_path_that_is_not_a_local_file_is_left_to_the_backend(
        self, on_disk, backend
    ):
        """A URL cannot be probed here, and the backend can open it."""
        on_disk._file_name = "s3://bucket/mesh.nc"
        on_disk.io.to_kerchunk("refs.json")
        assert backend.calls[0][0] == "s3://bucket/mesh.nc"

    def test_no_backend_raises_the_branded_error(self, on_disk, monkeypatch):
        """Without `pyramids-lazy` the error names what to install."""

        def absent():
            raise OptionalPackageDoesNotExist("install pyramids-lazy")

        monkeypatch.setattr(mesh_io, "require_compute_backend", absent)
        with pytest.raises(OptionalPackageDoesNotExist, match="pyramids-lazy"):
            on_disk.io.to_kerchunk("refs.json")


class TestCombineKerchunk:
    """Many files on one topology become one manifest."""

    def test_the_paths_and_options_are_forwarded(self, on_disk, backend):
        """There is no `lat`/`lon` on a mesh, so no dimension is named as identical."""
        paths = [on_disk.file_name, on_disk.file_name]
        assert on_disk.io.combine_kerchunk(paths, "refs.json") == {"refs": {}}
        assert backend.calls == [
            (
                paths,
                "refs.json",
                {
                    "concat_dims": ("time",),
                    "identical_dims": (),
                    "inline_threshold": 500,
                },
            )
        ]

    def test_it_reads_the_paths_not_the_mesh(self, built, on_disk, backend):
        """A mesh with no source file can still combine files."""
        built.io.combine_kerchunk([on_disk.file_name], "refs.json")
        assert backend.calls[0][0] == [on_disk.file_name]

    def test_one_classic_file_among_them_is_refused(self, on_disk, backend):
        """The error names the file that has to be rewritten."""
        with pytest.raises(ValueError, match="classic NetCDF.*ugrid.nc"):
            on_disk.io.combine_kerchunk([on_disk.file_name, CLASSIC], "refs.json")
        assert backend.calls == []
