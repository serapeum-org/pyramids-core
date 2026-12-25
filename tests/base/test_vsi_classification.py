"""One consistent ``/vsi`` taxonomy across the predicates that answer "is this a virtual path?" (#1969).

Three spellings had drifted: ``remote.is_remote`` read an *enumerated* prefix tuple that omitted five
handlers (``/vsisubfile/``, ``/vsi7z/``, ``/vsirar/``, ``/vsisparse/``, ``/vsicrypt/``); ``_io``'s
regex matched a superset including driver connection strings; and ``feature/_read`` kept a
hand-written local set that dropped ``/vsimem/`` and added ``/vsisubfile/`` to the archive-walk,
branding a ``/vsisubfile/`` source "absent" regardless of existence. This pins the one predicate,
``remote.is_vsi``, and the classification every site must agree on.
"""

from __future__ import annotations

import pytest

from pyramids.base.remote import is_remote, is_vsi
from pyramids.feature._read import _local_source_absent

# Resolved /vsi paths: every one is a virtual path (is_vsi) and remote (is_remote), whether or not it
# reads the network. The five that the enumerated is_remote tuple used to miss are marked.
_VSI_PATHS = [
    "/vsimem/x.parquet",
    "/vsizip/a.zip/inner.parquet",
    "/vsigzip/a.gz",
    "/vsitar/a.tar/inner.tif",
    "/vsis3/bucket/key.tif",
    "/vsicurl/https://foo/x.tif",
    "/vsisubfile/0_100,file.bin",  # previously absent from is_remote's enumerated tuple
    "/vsi7z/a.7z/inner",  # "
    "/vsirar/a.rar/inner",  # "
    "/vsisparse/a.xml",  # "
    "/vsicrypt/file.enc",  # "
    'NETCDF:"/vsizip/a.zip/x.nc"',  # driver connection string embedding a /vsi path
    "SENTINEL2_L2A:/vsizip/a.zip/MTD.xml",
]

_NON_VSI_PATHS = [
    "/home/user/data.tif",
    "C:/data/x.tif",
    "relative/dir/x.parquet",
    "/home/vsizip/not_a_handler.tif",  # "/vsi" not at a path boundary -> not virtual
]


class TestIsVsi:
    """``is_vsi`` recognises every resolved /vsi path and nothing else."""

    @pytest.mark.parametrize("path", _VSI_PATHS)
    def test_vsi_paths_are_virtual(self, path):
        assert is_vsi(path) is True, f"{path!r} should be a virtual path"

    @pytest.mark.parametrize("path", _NON_VSI_PATHS)
    def test_plain_paths_are_not_virtual(self, path):
        assert is_vsi(path) is False, f"{path!r} should not be a virtual path"


class TestIsRemoteCoversEveryVsi:
    """Every virtual path is also remote -- the enumerated tuple no longer omits five handlers."""

    @pytest.mark.parametrize("path", _VSI_PATHS)
    def test_vsi_paths_are_remote(self, path):
        assert is_remote(path) is True, f"{path!r} is a /vsi path and must be remote"


class TestLocalSourceAbsent:
    """``_local_source_absent`` probes only true local-archive containers, never other /vsi forms."""

    def test_vsisubfile_is_present_not_probed(self):
        """A ``/vsisubfile/`` source is virtual, so it is never branded absent (the live bug)."""
        assert _local_source_absent("/vsisubfile/0_100,no_such_file_xyz.bin") is False

    def test_vsimem_is_present_not_probed(self):
        """An in-memory ``/vsimem/`` source counts as present and is never walked on disk."""
        assert _local_source_absent("/vsimem/definitely_not_there_xyz.parquet") is False

    def test_missing_local_archive_is_absent(self):
        """A ``/vsizip/`` whose container file does not exist is still correctly reported absent."""
        assert (
            _local_source_absent("/vsizip/no_such_dir_xyz/a.zip/inner.parquet") is True
        )

    def test_missing_plain_local_path_is_absent(self):
        """A plain local path that is not there is reported absent."""
        assert _local_source_absent("no_such_directory_xyz/points.parquet") is True

    def test_remote_url_is_present(self):
        """A remote URL is never probed, so it counts as present."""
        assert _local_source_absent("https://example.com/points.parquet") is False
