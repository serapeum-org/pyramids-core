"""The FileManager openers share read_file's resolution and error branding (#1967).

``base/_file_manager`` exposes ``gdal_raster_open`` / ``gdal_mdarray_open`` / ``ogr_open`` as uniform
``(path, access, **kwargs)`` callables for the file managers. They used to re-derive a two-step
subset of :func:`pyramids.base._io.read_file` and so could not open an archive it opens, and reported
a missing path as a raw GDAL ``RuntimeError`` rather than ``FileNotFoundError``. These pin that they
now resolve archives and brand errors the same way read_file does.

(Handle *sharing* is deliberately NOT shared with read_file: the file managers own each handle's
lifecycle and must get an independent, unshared handle, so the openers keep bare ``gdal.Open`` --
see ``base/_file_manager`` and test_file_manager.)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyramids.base._file_manager import gdal_raster_open
from pyramids.base._io import read_file

_ZIP_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "virtual-file-system"
    / "one_compressed_file.zip"
)


class TestGdalRasterOpenMatchesReadFile:
    """``gdal_raster_open`` resolves archives and brands missing paths like ``read_file``."""

    def test_opens_zip_archive_like_read_file(self):
        """A zip-backed raster opens through the opener with the same shape read_file gives."""
        via_opener = gdal_raster_open(str(_ZIP_FIXTURE))
        via_read_file = read_file(str(_ZIP_FIXTURE))
        assert via_opener is not None, (
            "opener returned no dataset for a zip-backed raster"
        )
        assert via_opener.RasterXSize == via_read_file.RasterXSize, (
            f"opener {via_opener.RasterXSize} != read_file {via_read_file.RasterXSize}"
        )
        assert via_opener.RasterYSize == via_read_file.RasterYSize

    def test_missing_path_raises_file_not_found(self):
        """A missing local path is branded FileNotFoundError, matching read_file, not a raw error."""
        missing = "no_such_directory_xyz/missing.tif"
        with pytest.raises(FileNotFoundError):
            gdal_raster_open(missing)
