import io
import tarfile
from pathlib import Path
from typing import List

import pytest
from osgeo import gdal

from pyramids._io import _parse_path, extract_from_gz, extract_tar, read_file
from pyramids.base._errors import FileFormatNotSupportedError
from pyramids.dataset import Dataset
from pyramids.dataset._subdataset import SubDataset
from tests._helpers import write_raster


class TestZipFiles:
    def test_one_compressed_zip_file(
        self,
        one_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        first_file = multiple_compressed_file_zip_content[0]
        """zip file contzins only one compressed file"""
        res = _parse_path(one_compressed_file_zip)
        assert res == f"/vsizip/{one_compressed_file_zip}/{first_file}"

    def test_multiple_compressed_zip_file(
        self,
        multiple_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        first_file = multiple_compressed_file_zip_content[0]
        second_file = multiple_compressed_file_zip_content[1]
        """zip file contains multiple compressed file"""
        res = _parse_path(multiple_compressed_file_zip, file_i=0)
        assert res == f"/vsizip/{multiple_compressed_file_zip}/{first_file}"
        res = _parse_path(multiple_compressed_file_zip, file_i=1)
        assert res == f"/vsizip/{multiple_compressed_file_zip}/{second_file}"

    def test_give_path_inside_zip_file(
        self,
        multiple_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        first_file = multiple_compressed_file_zip_content[0]
        """zip file contains multiple compressed file"""
        res = _parse_path(f"{multiple_compressed_file_zip}/{first_file}")
        assert res == f"/vsizip/{multiple_compressed_file_zip}/{first_file}"


class TestGzipFiles:
    def test_one_compressed_gzip_file(self, one_compressed_file_gzip: str):
        """zip file contains only one compressed file"""
        res = _parse_path(one_compressed_file_gzip)
        assert res == f"/vsigzip/{one_compressed_file_gzip}"

    def test_multiple_compressed_gzip_file(
        self,
        multiple_compressed_file_gzip: str,
        multiple_compressed_file_gzip_content: List[str],
    ):
        """zip file contains only one compressed file"""
        first_file = multiple_compressed_file_gzip_content[0]
        second_file = multiple_compressed_file_gzip_content[1]

        res = _parse_path(multiple_compressed_file_gzip)
        assert res == f"/vsigzip/{multiple_compressed_file_gzip}/{first_file}"
        res = _parse_path(multiple_compressed_file_gzip, file_i=0)
        assert res == f"/vsigzip/{multiple_compressed_file_gzip}/{first_file}"
        res = _parse_path(multiple_compressed_file_gzip, file_i=1)
        assert res == f"/vsigzip/{multiple_compressed_file_gzip}/{second_file}"

    def test_give_path_inside_gzip_file(
        self,
        multiple_compressed_file_gzip: str,
        multiple_compressed_file_gzip_content: List[str],
    ):
        first_file = multiple_compressed_file_gzip_content[0]
        """zip file contains multiple compressed file"""
        res = _parse_path(f"{multiple_compressed_file_gzip}/{first_file}")
        assert res == f"/vsigzip/{multiple_compressed_file_gzip}/{first_file}"


def test_extract_from_gz(
    one_compressed_file_gzip,
    unzip_gzip_file_name,
):
    unzip_gzip_file_name = Path(unzip_gzip_file_name)
    extract_from_gz(one_compressed_file_gzip, unzip_gzip_file_name, delete=False)
    assert unzip_gzip_file_name.exists()
    # deleting the uncompressed file
    unzip_gzip_file_name.unlink()


class TestReadZip:
    def test_read_single_compressed_zip(self, one_compressed_file_zip: str):
        src = read_file(one_compressed_file_zip)
        assert isinstance(src, gdal.Dataset)
        assert src.GetDescription() == f"/vsizip/{one_compressed_file_zip}/1.asc"

    def test_multiple_compressed_zip_file(self, multiple_compressed_file_zip: str):
        src = read_file(multiple_compressed_file_zip)
        assert isinstance(src, gdal.Dataset)
        assert src.GetDescription() == f"/vsizip/{multiple_compressed_file_zip}/1.asc"


class TestReadGzip:
    def test_read_single_compressed_gzip(self, one_compressed_file_gzip: str):
        src = read_file(one_compressed_file_gzip)
        assert isinstance(src, gdal.Dataset)
        assert src.GetDescription() == f"/vsigzip/{one_compressed_file_gzip}"

    def test_multiple_compressed_gzip_file_error(
        self, multiple_compressed_file_gzip: str
    ):
        with pytest.raises(FileFormatNotSupportedError):
            read_file(multiple_compressed_file_gzip)

    def test_multiple_compressed_gzip_file_with_internal_path(
        self,
        multiple_compressed_file_gzip: str,
        multiple_compressed_file_gzip_content: List[str],
    ):
        first_file = multiple_compressed_file_gzip_content[0]
        with pytest.raises(FileFormatNotSupportedError):
            read_file(f"{multiple_compressed_file_gzip}/{first_file}")


class TestReadTar:
    def test_read_single_compressed(self, one_compressed_file_tar: str):
        src = read_file(one_compressed_file_tar)
        assert isinstance(src, gdal.Dataset)

    def test_multiple_compressed_tar_file_with_internal_path(
        self,
        multiple_compressed_file_tar: str,
        multiple_compressed_file_gzip_content: List[str],
    ):
        first_file = multiple_compressed_file_gzip_content[0]
        src = read_file(f"{multiple_compressed_file_tar}/{first_file}")
        assert isinstance(src, gdal.Dataset)


class TestHttpsrequest:
    @pytest.mark.vfs
    def test_read_from_aws(self):
        url = (
            "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/31/U/FU/2020/3"
            "/S2A_31UFU_20200328_0_L2A/B01.tif"
        )
        src = read_file(url)
        assert src.RasterXSize == 1830
        assert src.RasterYSize == 1830
        assert isinstance(src, gdal.Dataset)


import gzip
import shutil
import tempfile

import numpy as np

from pyramids._io import (
    _archive_dir_vsi,
    _get_tar_path,
    _infer_archive_kind,
    _is_gzip,
    _is_resolved_vsi,
    _is_tar,
    _is_zip,
    extract_from_gz,
    insert_space,
    to_ascii,
)

pytestmark = pytest.mark.core


class TestExtractFromGzDelete:
    """Tests for extract_from_gz with delete=True."""

    def test_extract_and_delete_input(self, tmp_path):
        """Extracting with delete=True should remove the original .gz file."""
        # create a temporary gzip file
        content = b"Hello World compressed content"
        gz_path = tmp_path / "test_delete.gz"
        out_path = tmp_path / "test_delete_output.txt"
        with gzip.open(gz_path, "wb") as f:
            f.write(content)
        assert gz_path.exists(), "gz file should exist before extraction"
        extract_from_gz(gz_path, out_path, delete=True)
        assert out_path.exists(), "output file should exist after extraction"
        assert not gz_path.exists(), "gz file should be deleted when delete=True"
        # verify content
        with open(out_path, "rb") as f:
            assert f.read() == content, "extracted content should match original"


class TestReadFileTypeError:
    """Tests for read_file with non-string path."""

    def test_non_string_path_raises_type_error(self):
        """Passing a non-string/non-Path path to read_file should raise TypeError."""
        with pytest.raises(TypeError, match="string or Path type"):
            read_file(12345)

    def test_list_path_raises_type_error(self):
        """Passing a list as path to read_file should raise TypeError."""
        with pytest.raises(TypeError, match="string or Path type"):
            read_file(["file1.tif", "file2.tif"])


class TestReadFileNotFound:
    """Tests for read_file when the file does not exist."""

    def test_nonexistent_file_raises(self):
        """Reading a file that does not exist should raise an error."""
        with pytest.raises((FileNotFoundError, RuntimeError)):
            read_file("/nonexistent/path/to/file_that_does_not_exist.tif")

    def test_nonexistent_compressed_file_raises(self):
        """Reading a non-existent .zip file should raise an error."""
        with pytest.raises((FileNotFoundError, RuntimeError)):
            read_file("nonexistent_file.zip")

    def test_unrecognized_format_non_compressed_reraises(self):
        """A file with unrecognized format and non-compressed extension re-raises the original error."""
        with pytest.raises((FileNotFoundError, RuntimeError)):
            read_file("/nonexistent/path/to/bad_format.xyz")


class TestReadFileExceptionBranches:
    """Tests covering exception handling branches in read_file using mocks."""

    def test_not_recognized_format_compressed_raises_file_format_not_supported(
        self, monkeypatch
    ):
        """When GDAL raises 'not recognized' for a compressed path, FileFormatNotSupportedError is raised."""
        import pyramids.base._io as io_mod

        def mock_parse_path(path, file_i=0):
            """Return a path ending in .gz to trigger compressed branch."""
            return "fake_path.gz"

        def mock_open_shared(path, access):
            """Simulate GDAL raising 'not recognized' for a compressed file."""
            raise RuntimeError(f"'{path}' not recognized as a supported file format.")

        monkeypatch.setattr(io_mod, "_parse_path", mock_parse_path)
        monkeypatch.setattr(gdal, "OpenShared", mock_open_shared)
        with pytest.raises(FileFormatNotSupportedError):
            read_file("some_file.tif")

    def test_not_recognized_format_non_compressed_reraises(self, monkeypatch):
        """When GDAL raises 'not recognized' for a non-compressed file, the original error is re-raised."""
        import pyramids.base._io as io_mod

        def mock_parse_path(path, file_i=0):
            """Return a non-compressed path."""
            return "fake_path.tif"

        def mock_open_shared(path, access):
            """Simulate GDAL raising 'not recognized' for a regular file."""
            raise RuntimeError(f"'{path}' not recognized as a supported file format.")

        monkeypatch.setattr(io_mod, "_parse_path", mock_parse_path)
        monkeypatch.setattr(gdal, "OpenShared", mock_open_shared)
        with pytest.raises(RuntimeError, match="not recognized"):
            read_file("some_file.tif")

    def test_no_such_file_raises_file_not_found(self, monkeypatch):
        """When GDAL raises 'No such file or directory', FileNotFoundError is raised."""
        import pyramids.base._io as io_mod

        def mock_parse_path(path, file_i=0):
            """Return a non-compressed path."""
            return "missing_file.tif"

        def mock_open_shared(path, access):
            """Simulate GDAL raising 'No such file or directory'."""
            raise RuntimeError(f"'{path}': No such file or directory")

        monkeypatch.setattr(io_mod, "_parse_path", mock_parse_path)
        monkeypatch.setattr(gdal, "OpenShared", mock_open_shared)
        with pytest.raises(FileNotFoundError, match="does not exist"):
            read_file("missing_file.tif")

    def test_other_exception_reraises(self, monkeypatch):
        """When GDAL raises an unrecognized error, the original exception is re-raised."""
        import pyramids.base._io as io_mod

        def mock_parse_path(path, file_i=0):
            """Return a non-compressed path."""
            return "some_file.tif"

        def mock_open_shared(path, access):
            """Simulate GDAL raising an unknown error."""
            raise RuntimeError("some completely unexpected GDAL error")

        monkeypatch.setattr(io_mod, "_parse_path", mock_parse_path)
        monkeypatch.setattr(gdal, "OpenShared", mock_open_shared)
        with pytest.raises(RuntimeError, match="unexpected"):
            read_file("some_file.tif")


class TestToAscii:
    """Tests for to_ascii function."""

    def test_non_string_path_raises_type_error(self):
        """Passing a non-string/non-Path path to to_ascii should raise TypeError."""
        arr = np.ones((3, 3), dtype=np.float32)
        with pytest.raises(TypeError, match="string or Path type"):
            to_ascii(arr, 1.0, 0.0, 0.0, -9999.0, 12345)

    def test_existing_file_raises_file_exists_error(self, tmp_path):
        """Writing to an existing file should raise FileExistsError."""
        arr = np.ones((3, 3), dtype=np.float32)
        path = str(tmp_path / "existing.asc")
        # create the file first
        with open(path, "w") as f:
            f.write("dummy")
        with pytest.raises(FileExistsError, match="same path"):
            to_ascii(arr, 1.0, 0.0, 0.0, -9999.0, path)


class TestGetTarPath:
    """Tests for _get_tar_path."""

    def test_tar_path_with_internal_path(self):
        """A path containing .tar with an internal path should get /vsitar/ prefix."""
        result = _get_tar_path("archive.tar/internal_file.asc")
        assert result == "/vsitar/archive.tar/internal_file.asc", (
            f"Expected /vsitar/ prefix with internal path, got {result}"
        )

    def test_tar_path_without_internal_path(self):
        """A .tar path without internal path should still get /vsitar/ prefix."""
        result = _get_tar_path("archive.tar")
        assert result == "/vsitar/archive.tar", (
            f"Expected /vsitar/ prefix, got {result}"
        )


class TestInsertSpace:
    """Tests for insert_space helper."""

    def test_insert_space_adds_trailing_spaces(self):
        """insert_space should append two trailing spaces."""
        result = insert_space(42)
        assert result == "42  ", f"Expected '42  ', got '{result}'"

    def test_insert_space_with_string(self):
        """insert_space with string input should append two trailing spaces."""
        result = insert_space("hello")
        assert result == "hello  ", f"Expected 'hello  ', got '{result}'"


class TestHelperFunctions:
    """Tests for _is_zip, _is_gzip, _is_tar."""

    def test_is_zip_with_zip_extension(self):
        """_is_zip should return True for .zip files."""
        assert _is_zip("file.zip") is True, "file.zip should be identified as zip"

    def test_is_zip_with_internal_path(self):
        """_is_zip should return True for paths containing .zip."""
        assert _is_zip("file.zip/internal.asc") is True, (
            "path containing .zip should be identified"
        )

    def test_is_zip_non_zip(self):
        """_is_zip should return False for non-zip files."""
        assert _is_zip("file.tif") is False, "file.tif should not be zip"

    def test_is_gzip_with_gz_extension(self):
        """_is_gzip should return True for .gz files."""
        assert _is_gzip("file.gz") is True, "file.gz should be identified as gzip"

    def test_is_gzip_non_gz(self):
        """_is_gzip should return False for non-gz files."""
        assert _is_gzip("file.tif") is False, "file.tif should not be gzip"

    def test_is_tar_with_tar_extension(self):
        """_is_tar should return True for .tar files."""
        assert _is_tar("file.tar") is True, "file.tar should be identified as tar"

    def test_is_tar_with_tar_gz_extension(self):
        """_is_tar should return True for .tar.gz files."""
        assert _is_tar("file.tar.gz") is True, "file.tar.gz should be identified as tar"

    def test_is_tar_non_tar(self):
        """_is_tar should return False for non-tar files."""
        assert _is_tar("file.tif") is False, "file.tif should not be tar"


class TestVsiPathNotDoubleWrapped:
    """A path already routed through a GDAL /vsi* handler is left alone (#1055)."""

    def test_is_resolved_vsi_flags_only_real_prefixes(self):
        """It matches a leading or driver-embedded /vsi*, not a directory or drive named vsi<x>."""
        assert _is_resolved_vsi("/vsizip/a.zip/b.asc"), "bare /vsizip/ path"
        assert _is_resolved_vsi(
            "SENTINEL2_L2A:/vsizip/a.zip/x.SAFE/m.xml:60m:EPSG_32632"
        ), "driver-prefixed /vsizip/ connection string"
        assert _is_resolved_vsi('NETCDF:"/vsizip/a.zip/x.nc":tos'), (
            "quoted /vsizip/ path"
        )
        assert _is_resolved_vsi("NETCDF:/vsicurl_streaming/https://h/x.nc:v"), (
            "an underscore-bearing handler (vsicurl_streaming) still matches"
        )
        assert not _is_resolved_vsi("data/a.zip"), "a real archive is not a vsi path"
        assert not _is_resolved_vsi("data/a.zip/b.asc"), "an archive member is not vsi"
        assert not _is_resolved_vsi("C:/data/vsix/a.zip"), (
            "a .vsix folder is not a prefix"
        )
        assert not _is_resolved_vsi("archive.zip/vsi1/inner.asc"), (
            "an inner vsi1/ member folder is not a prefix"
        )
        # A drive-letter colon must not be read as a driver scheme (it is one char, a
        # scheme is >= 2), so an archive under a drive-root dir named vsi<x> stays local.
        assert not _is_resolved_vsi("C:/vsizip/a.zip/inner.tif"), (
            "a Windows drive letter is not a driver scheme"
        )
        assert not _is_resolved_vsi("D:/vsitar/data.tar/inner.tif"), (
            "a drive-root vsitar/ directory is a real archive path"
        )

    def test_parse_path_leaves_a_driver_embedded_vsi_string_unchanged(self):
        """_parse_path returns a driver-embedded /vsizip/ string unchanged — the real #1055 trigger.

        is_remote is False for a driver-prefixed connection string, so before the fix it
        reached the detectors and was double-wrapped into /vsizip/SENTINEL2_L2A:/vsizip/… .
        """
        conn = "SENTINEL2_L2A:/vsizip/data/product.zip/X.SAFE/MTD.xml:60m:EPSG_32632"
        assert _parse_path(conn) == conn, (
            "a resolved driver connection string passes through"
        )
        nc = 'NETCDF:"/vsizip/data/x.zip/multi.nc":tos'
        assert _parse_path(nc) == nc, (
            "a quoted /vsizip/ netCDF subdataset passes through"
        )

    def test_infer_archive_kind_still_resolves_a_raw_vsi_archive(self):
        """The guard stays out of the detectors, so from_archive(kind='auto') still works on /vsi* input.

        Regression guard: routing the guard through the shared detectors would make
        _infer_archive_kind return None and _archive_dir_vsi raise on a raw /vsi* archive.
        """
        assert _infer_archive_kind("/vsizip/data/x.zip") == "zip", (
            "raw /vsizip/ classifies"
        )
        assert _infer_archive_kind("/vsis3/bucket/a.zip") == "zip", (
            "an /vsis3/ archive classifies"
        )
        assert _archive_dir_vsi("/vsizip/data/x.zip", "auto") == "/vsizip/data/x.zip", (
            "auto-kind resolves a raw /vsi* archive, does not raise"
        )

    def test_parse_path_passes_a_bare_vsizip_member_through(
        self,
        multiple_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        """A bare /vsizip/ member is returned unchanged (via the is_remote short-circuit)."""
        member = multiple_compressed_file_zip_content[0]
        resolved = f"/vsizip/{multiple_compressed_file_zip}/{member}"
        assert _parse_path(resolved) == resolved, (
            "a resolved /vsizip/ path passes through"
        )

    def test_read_file_opens_a_bare_vsizip_member(
        self,
        multiple_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        """The low-level reader opens an already-/vsizip/ member without re-wrapping it."""
        member = multiple_compressed_file_zip_content[0]
        src = read_file(f"/vsizip/{multiple_compressed_file_zip}/{member}")
        assert isinstance(src, gdal.Dataset), "a resolved /vsizip/ member must open"

    def test_subdataset_open_reopens_a_vsizip_name(
        self,
        multiple_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        """SubDataset.open() reopens a bare /vsizip/ member end-to-end (via the is_remote path).

        The driver-embedded shape that #1055 actually reported is guarded by
        test_parse_path_leaves_a_driver_embedded_vsi_string_unchanged; this exercises the
        full SubDataset.open -> read_file -> _parse_path chain on a real openable member.
        """
        member = multiple_compressed_file_zip_content[0]
        name = f"/vsizip/{multiple_compressed_file_zip}/{member}"
        assert SubDataset(name, "member", 0).open().band_count >= 1, (
            "the drill-in reopens"
        )

    def test_bare_archive_member_still_resolves(
        self,
        multiple_compressed_file_zip: str,
        multiple_compressed_file_zip_content: List[str],
    ):
        """The real archive.zip/member convenience path is unaffected by the guard."""
        member = multiple_compressed_file_zip_content[0]
        assert (
            Dataset.read_file(f"{multiple_compressed_file_zip}/{member}").band_count
            >= 1
        ), "a bare archive member must still open"


_GZIPPED_TAR_SPELLINGS = ["bundle.tar.gz", "bundle.tgz", "BUNDLE.TGZ"]
"""Three names for one byte-identical gzipped tar; all must read alike (#1950)."""

_ARCHIVE_LOOKALIKE_DIRS = ["data.zip.d", "my.gz.folder", "release.tar.d"]
"""Ordinary directories whose *name* embeds an archive suffix (#1951)."""


def _tar_one_raster(tmp_path: Path, name: str) -> Path:
    """Write a 4x4 raster and tar it, gzipped, under `name`.

    Args:
        tmp_path: Test-scoped directory.
        name: Archive file name to create inside `tmp_path`.

    Returns:
        Path: The created archive.
    """
    (tmp_path / "src").mkdir(parents=True, exist_ok=True)
    source = Path(
        write_raster(
            tmp_path / "src" / "inner.tif",
            np.ones((4, 4), "float32"),
            (0.0, 4.0),
        )
    )
    archive = tmp_path / name
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(source, arcname="inner.tif")
    return archive


class TestArchiveExtensionVocabulary:
    """One vocabulary decides what is an archive, case-folded and segment-anchored.

    Covers #1950 (`.tgz` and uppercase spellings were unknown to the dispatching
    predicates while the byte-identical `.tar.gz` worked) and #1951 (a bare
    substring match routed an ordinary file under a `data.zip.d` directory down
    the archive path).
    """

    @pytest.mark.parametrize("name", _GZIPPED_TAR_SPELLINGS)
    def test_read_file_reads_every_gzipped_tar_spelling(self, tmp_path, name):
        """`read_file` opens a member of `.tar.gz`, `.tgz` and `.TGZ` alike.

        Args:
            tmp_path: Test-scoped directory.
            name: One of the three equivalent archive spellings.

        Test scenario:
            The three archives are byte-identical apart from their name, so a
            member read must succeed for all three.
        """
        archive = _tar_one_raster(tmp_path, name)
        dataset = Dataset.read_file(f"{archive}/inner.tif")
        assert dataset.shape == (1, 4, 4), (
            f"{name}: expected (1, 4, 4), got {dataset.shape}"
        )

    @pytest.mark.parametrize("name", _GZIPPED_TAR_SPELLINGS)
    def test_from_archive_infers_every_gzipped_tar_spelling(self, tmp_path, name):
        """`from_archive(kind='auto')` infers the kind for all three spellings.

        Args:
            tmp_path: Test-scoped directory.
            name: One of the three equivalent archive spellings.

        Test scenario:
            Inference must reach the `tgz` / `tar.gz` keys of the handler map,
            which it previously could not.
        """
        archive = _tar_one_raster(tmp_path, name)
        dataset = Dataset.from_archive(str(archive))
        assert dataset.shape == (1, 4, 4), (
            f"{name}: expected (1, 4, 4), got {dataset.shape}"
        )

    @pytest.mark.parametrize("parent", _ARCHIVE_LOOKALIKE_DIRS)
    def test_directory_named_like_an_archive_is_not_an_archive(self, tmp_path, parent):
        """An ordinary raster under an archive-looking directory still reads.

        Args:
            tmp_path: Test-scoped directory.
            parent: A directory name embedding an archive suffix.

        Test scenario:
            `data.zip.d/file.tif` is a plain file path; matching the archive
            suffix anywhere in the string sent it to `/vsizip/` and made it
            unreadable.
        """
        (tmp_path / parent).mkdir(parents=True, exist_ok=True)
        path = write_raster(
            tmp_path / parent / "file.tif",
            np.ones((4, 4), "float32"),
            (0.0, 4.0),
        )
        dataset = Dataset.read_file(str(path))
        assert dataset.shape == (1, 4, 4), (
            f"{parent}: expected (1, 4, 4), got {dataset.shape}"
        )

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("a.zip", "zip"),
            ("a.ZIP", "zip"),
            ("a.tar", "tar"),
            ("a.tgz", "tar"),
            ("a.TGZ", "tar"),
            ("a.tar.gz", "tar"),
            ("a.TAR.GZ", "tar"),
            ("a.gz", "gzip"),
            ("a.GZ", "gzip"),
            ("plain.tif", None),
            ("data.zip.d/file.tif", None),
            ("my.gz.folder/file.tif", None),
        ],
    )
    def test_infer_archive_kind_vocabulary(self, path, expected):
        """The inferred kind is case-folded and anchored on a path segment.

        Args:
            path: Candidate path to classify.
            expected: The kind inference must report, or `None`.

        Test scenario:
            `.tgz` and the uppercase spellings must resolve, and a directory
            name that merely embeds a suffix must not.
        """
        assert _infer_archive_kind(path) == expected, (
            f"{path!r}: expected {expected!r}, got {_infer_archive_kind(path)!r}"
        )

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("archive.zip/internal.asc", "zip"),
            ("bundle.tar/1.asc", "tar"),
            ("bundle.tar.gz/1.asc", "tar"),
            ("bundle.tgz/1.asc", "tar"),
            ("one.gz/inner.asc", "gzip"),
        ],
    )
    def test_member_form_keeps_matching_mid_path(self, path, expected):
        """The documented `archive.zip/member` form stays an archive.

        Args:
            path: A member path whose archive suffix sits mid-string.
            expected: The kind inference must report.

        Test scenario:
            Anchoring must not narrow to a suffix match: the doctested member
            form puts the archive suffix in the middle of the path.
        """
        assert _infer_archive_kind(path) == expected, (
            f"{path!r}: expected {expected!r}, got {_infer_archive_kind(path)!r}"
        )


class TestTarExtractionSafety:
    """`extract_tar` refuses members that would escape the extraction directory.

    A downloaded tar is attacker-controlled input; a member named `../../evil`
    would otherwise be written outside `dest` ("tarslip", CVE-2007-4559).
    """

    def test_traversing_member_is_refused_by_name(self, tmp_path):
        """A `..` member raises, names itself, and writes nothing outside `dest`.

        Args:
            tmp_path: Test-scoped directory.

        Test scenario:
            A tar carrying one ordinary member and one `../../escaped.txt` must
            be refused outright rather than partially extracted, and the error
            must name the offending member so the caller can see what was
            hostile.
        """
        archive = tmp_path / "evil.tar"
        payload = b"x"
        with tarfile.open(archive, "w") as handle:
            for name in ("good.txt", "../../escaped.txt"):
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                handle.addfile(info, io.BytesIO(payload))

        dest = tmp_path / "out"
        dest.mkdir()
        with pytest.raises(ValueError, match=r"escaped\.txt"):
            extract_tar(archive, dest)
        assert not (tmp_path.parent / "escaped.txt").exists(), (
            "a traversing member escaped the extraction directory"
        )

    def test_safe_members_extract_and_are_listed(self, tmp_path):
        """An ordinary tar extracts its files and reports their names.

        Args:
            tmp_path: Test-scoped directory.

        Test scenario:
            The guard must not reject legitimate members -- the happy path has
            to keep working, directories included.
        """
        archive = tmp_path / "plain.tar"
        payload = b"data"
        with tarfile.open(archive, "w") as handle:
            info = tarfile.TarInfo("nested/file.txt")
            info.size = len(payload)
            handle.addfile(info, io.BytesIO(payload))

        dest = tmp_path / "out"
        members = extract_tar(archive, dest)
        assert members == ["nested/file.txt"], f"unexpected members {members}"
        assert (dest / "nested" / "file.txt").read_bytes() == payload
