"""A path to a file inside an archive opens it, however the path is spelled."""

from __future__ import annotations

import os
import shutil
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pyramids.base._io import _parse_path
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

pytestmark = pytest.mark.core

ARCHIVES = [
    "low.zip",
    "UP.ZIP",
    "Mixed.Zip",
    "low.tar",
    "UP.TAR",
    "low.tar.gz",
    "UP.TAR.GZ",
    "low.tgz",
    "UP.TGZ",
]
MEMBERS = ["a.{}", "sub/a.{}", "sub/deep/a.{}"]


@pytest.fixture(scope="module")
def archives(tmp_path_factory) -> Path:
    """A folder with one raster and one vector file in every kind of archive."""
    folder = tmp_path_factory.mktemp("archives")
    raster, vector = folder / "a.tif", folder / "a.geojson"
    geo_ref = GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326)
    Dataset.from_array(np.ones((2, 2)), geo_ref=geo_ref).io.to_file(raster)
    FeatureCollection.from_bbox((0, 0, 1, 1), epsg=4326).to_file(
        vector, driver="GeoJSON"
    )
    files = [
        (path, member.format(path.suffix[1:]))
        for path in (raster, vector)
        for member in MEMBERS
    ]
    for name in ARCHIVES:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(folder / name, "w") as archive:
                for path, member in files:
                    archive.write(path, member)
        else:
            mode = "w" if name.lower().endswith(".tar") else "w:gz"
            with tarfile.open(folder / name, mode) as archive:
                for path, member in files:
                    archive.add(path, member)
    return folder


@pytest.mark.parametrize("member", MEMBERS)
@pytest.mark.parametrize("name", ARCHIVES)
class TestEverySpelling:
    """The case of the extension and the separators in the path make no difference."""

    @staticmethod
    def _open(path: str) -> None:
        """Read the raster and the vector file that the path stands for."""
        assert Dataset.read_file(path.format("tif")).io.read_array().sum() == 4
        assert len(FeatureCollection.read_file(path.format("geojson"))) == 1
        assert FeatureCollection.feature_count(path.format("geojson")) == 1

    def test_forward_slashes(self, archives, monkeypatch, name, member):
        monkeypatch.chdir(archives)
        self._open(f"{name}/{member}")

    def test_backslashes(self, archives, monkeypatch, name, member):
        monkeypatch.chdir(archives)
        self._open(f"{name}/{member}".replace("/", "\\"))

    def test_a_native_absolute_path(self, archives, name, member):
        """What `str(Path(...))` gives, which has backslashes on Windows."""
        self._open(str(archives / name / member))


class TestNamesThatOnlyLookLikeAnArchive:
    """A folder whose name holds an archive extension does not get in the way."""

    @pytest.mark.parametrize("folder", ["x.zip.d", "My.zip folder", "x.zip", "X.ZIP"])
    @pytest.mark.parametrize("name", ["low.zip", "UP.ZIP"])
    def test_an_archive_in_such_a_folder(self, archives, tmp_path, folder, name):
        """The archive is opened, and gives its first file when no member is named."""
        (tmp_path / folder).mkdir()
        shutil.copy(archives / name, tmp_path / folder / name)
        assert Dataset.read_file(tmp_path / folder / name).rows == 2

    def test_a_file_in_such_a_folder(self, archives, tmp_path):
        """A plain file is read from disk, not looked up in an archive."""
        (tmp_path / "x.zip.d").mkdir()
        path = shutil.copy(archives / "a.tif", tmp_path / "x.zip.d" / "a.tif")
        assert _parse_path(path) == str(path)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("d/x.zip/a.tif", "/vsizip/d/x.zip/a.tif"),
        ("d/X.ZIP/a.tif", "/vsizip/d/X.ZIP/a.tif"),
        (r"C:\d\x.zip\sub\a.tif", r"/vsizip/C:\d\x.zip/sub/a.tif"),
        (r"\\host\share\x.tgz\sub\a.tif", r"/vsitar/\\host\share\x.tgz/sub/a.tif"),
        (r"d\x.tar.gz\sub/a.tif", r"/vsitar/d\x.tar.gz/sub/a.tif"),
        ("x.zip/in.zip/a.tif", "/vsizip/x.zip/in.zip/a.tif"),
    ],
)
def test_only_the_part_inside_the_archive_is_rewritten(path, expected):
    """The path of the archive itself stays as the caller wrote it."""
    assert _parse_path(path) == expected


def test_a_missing_member_is_still_an_error(archives):
    """Rewriting the separators does not make a member that is not there appear."""
    with pytest.raises(Exception, match=r"nope\.tif|does not exist"):
        Dataset.read_file(os.path.join(archives, "UP.ZIP", "sub", "nope.tif"))
