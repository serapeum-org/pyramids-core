"""Tests for `Dataset.empty_like` and the allocation helpers it shares with `create`.

These cover issue #470 task A1: header-only, disk-backed, tiled / sparse / BigTIFF allocation
that out-of-core algorithms fill window-by-window via `write_array(window=)`.

Split out of `test_create_empty.py`, which 0.90.0 deleted with the `create_empty` alias it was
named for (#1645). Only `TestCreateEmpty` belonged to that alias; `empty_like`,
`_resolves_to_gtiff` and `OUT_OF_CORE_CREATION_OPTIONS` are all still live and public, and
deleting the file took their only coverage with it.
"""

from __future__ import annotations

import subprocess
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._errors import DriverNotExistError, FileFormatNotSupportedError
from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset, NoDataSentinelWarning, Window
from pyramids.dataset.dataset import OUT_OF_CORE_CREATION_OPTIONS, _resolves_to_gtiff

pytestmark = pytest.mark.core


class TestEmptyLike:
    """Tests for :meth:`pyramids.dataset.Dataset.empty_like`."""

    @pytest.fixture
    def template(self) -> Dataset:
        """A small 3-band float32 template with geo / epsg / nodata set.

        Returns:
            Dataset: 3 x 4 x 5 in-memory raster at EPSG:4326, nodata -9999.
        """
        return Dataset.from_array(
            np.ones((3, 4, 5), dtype="float32"),
            no_data_value=-9999.0,
            geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=0.5, epsg=4326),
        )

    def test_copies_template_footprint(self, template: Dataset):
        """``empty_like`` reproduces the template's shape, geo, epsg, and nodata.

        Test scenario:
            With no overrides, the output matches every spatial property of the
            template and stamps the same nodata.
        """
        out = Dataset.empty_like(template)
        assert (out.rows, out.columns, out.band_count) == (
            4,
            5,
            3,
        ), f"shape mismatch: {(out.rows, out.columns, out.band_count)}"
        assert out.geotransform == template.geotransform, "geotransform drift"
        assert out.epsg == template.epsg, "epsg drift"
        assert out.no_data_value[0] == template.no_data_value[0], "nodata drift"

    def test_dtype_override(self, template: Dataset):
        """``dtype`` overrides the template's data type.

        Test scenario:
            Requesting ``int16`` produces an int16 raster while keeping every spatial
            property from the float32 template.
        """
        out = Dataset.empty_like(template, dtype="int16")
        assert out.dtype[0] == "int16", f"dtype not overridden: {out.dtype[0]}"
        assert (out.rows, out.columns) == (4, 5), "shape changed under dtype override"

    def test_bands_override(self, template: Dataset):
        """``bands`` overrides the template's band count.

        Test scenario:
            Requesting a single band from a 3-band template yields a 1-band output
            with the template's footprint.
        """
        out = Dataset.empty_like(template, bands=1)
        assert out.band_count == 1, f"band count not overridden: {out.band_count}"

    def test_inherits_per_band_nodata(self):
        """empty_like preserves each band's no-data value, not just band 0's.

        Test scenario:
            Build a 3-band template whose bands carry *different* no-data sentinels,
            then ``empty_like`` it with the band count unchanged. Every band's sentinel
            must be copied through — previously only band 0's value was broadcast to all
            bands, losing the per-band values.
        """
        arr = np.ones((3, 4, 5), dtype="float32")
        template = Dataset.from_array(
            arr,
            no_data_value=[-1.0, -2.0, -3.0],
            geo_ref=GeoReference(top_left_corner=(0.0, 10.0), cell_size=0.5, epsg=4326),
        )
        out = Dataset.empty_like(template)
        assert list(out.no_data_value) == pytest.approx([-1.0, -2.0, -3.0]), (
            f"per-band no-data not preserved, got {out.no_data_value}"
        )

    def test_nodata_override(self, template: Dataset):
        """An explicit ``no_data_value`` overrides the template's sentinel.

        Test scenario:
            Passing ``no_data_value=0`` stamps 0 instead of inheriting the template's
            -9999.
        """
        out = Dataset.empty_like(template, no_data_value=0)
        assert out.no_data_value[0] == 0, (
            f"nodata override ignored: {out.no_data_value[0]}"
        )

    def test_explicit_none_nodata_stamps_no_sentinel_mem(self, template: Dataset):
        """In-RAM ``empty_like(no_data_value=None)`` stamps no sentinel and does not warn.

        Test scenario:
            Passing ``no_data_value=None`` explicitly (distinct from the
            ``INHERIT_NO_DATA`` default that copies the template's -9999, and from an
            override value) routes through ``_build_dataset`` with no-data set to None,
            which skips the band fill. With no ``path`` the result is an in-RAM MEM
            raster, so the disk-only ``NoDataSentinelWarning`` must NOT fire; the
            first-band no-data must be None.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error", NoDataSentinelWarning)
            out = Dataset.empty_like(template, no_data_value=None)
        assert out.no_data_value[0] is None, (
            f"expected no no-data sentinel, got {out.no_data_value[0]}"
        )

    def test_none_nodata_disk_warns(self, template: Dataset, tmp_path: Path):
        """Disk-backed ``empty_like(no_data_value=None)`` emits NoDataSentinelWarning.

        Test scenario:
            With a ``path`` the result is a sparse GTiff, where a missing sentinel makes
            unwritten blocks read back as 0 — so a ``NoDataSentinelWarning`` must be
            emitted. Complement of the MEM case above.
        """
        path = tmp_path / "like_no_nodata.tif"
        with pytest.warns(NoDataSentinelWarning, match="read back as"):
            out = Dataset.empty_like(template, no_data_value=None, path=path)
        assert out.no_data_value[0] is None, (
            f"expected no no-data sentinel, got {out.no_data_value[0]}"
        )

    def test_disk_backed_roundtrip(self, template: Dataset, tmp_path: Path):
        """A disk-backed ``empty_like`` writes, reopens, and round-trips a window.

        Test scenario:
            With a path, the output is a GTiff; a window written into it survives a
            reopen.
        """
        path = tmp_path / "like.tif"
        out = Dataset.empty_like(template, path=path)
        # template is 3-band, so target band 0 explicitly when writing a 2-D block.
        out.io.write_array(
            np.full((2, 2), 7.0, dtype="float32"), band=0, window=Window(0, 0, 2, 2)
        )
        del out
        reopened = Dataset.read_file(str(path))
        back = reopened.io.read_array(band=0, window=[0, 0, 2, 2])
        assert back.tolist() == [
            [7.0, 7.0],
            [7.0, 7.0],
        ], f"empty_like disk window did not round-trip: {back}"

    def test_options_without_path_raises(self, template):
        """`options` with no `path` raises instead of being silently dropped.

        Args:
            template: The template raster fixture.

        Test scenario:
            The MEM target takes no creation options, so accepting them would
            drop the caller's list without a word. `create` pins its own
            copy of this guard; `empty_like`'s twin was unpinned, which is how
            its message drifted out of step.
        """
        with pytest.raises(ValueError, match="apply only to a disk driver"):
            Dataset.empty_like(template, options=["TILED=YES"])

    def test_a_non_gtiff_target_does_not_warn_about_sparse_blocks(
        self, template, tmp_path, recwarn
    ):
        """A `.nc` target with no no-data does not cite sparse blocks.

        Args:
            template: The template raster fixture.
            tmp_path: Temporary directory fixture.
            recwarn: Pytest's warning recorder.

        Test scenario:
            The warning explains that unwritten *sparse* blocks read back as 0,
            which only a sparse GTiff does. `empty_like` gated it on "a path was
            given", which meant a netCDF got a warning whose stated reason does
            not apply to it.
        """
        Dataset.empty_like(
            template, no_data_value=None, path=tmp_path / "like.nc"
        ).close()
        sentinel = [w for w in recwarn if issubclass(w.category, NoDataSentinelWarning)]
        assert not sentinel, (
            f"a netCDF target must not warn about sparse blocks: "
            f"{[str(w.message) for w in sentinel]}"
        )


class TestCreateDatasetGuard:
    """The low-level allocator's own options-without-path guard."""

    def test_options_without_path_raises(self):
        """`_create_dataset` refuses creation options for an in-memory raster.

        Test scenario:
            `create` and `empty_like` each guard this before delegating,
            so the allocator's own check is the backstop for any other caller
            reaching it directly. It was the one branch of the reworked
            creation-option selection that no test exercised.
        """
        with pytest.raises(ValueError, match="creation options need a path"):
            Dataset._create_dataset(4, 4, 1, gdal.GDT_Float32, options=["TILED=YES"])


class TestResolvesToGtiff:
    """The shared "does this path select GTiff" predicate."""

    @pytest.mark.parametrize(
        "path, expected",
        [
            (None, False),
            ("out.tif", True),
            ("out.tiff", True),
            ("out.TIF", True),
            ("out.nc", False),
            ("out.img", False),
            (Path("out.tif"), True),
        ],
        ids=["none", "tif", "tiff", "upper", "nc", "img", "path-object"],
    )
    def test_only_a_gtiff_path_is_true(self, path, expected):
        """Only a path whose extension resolves to GTiff is true.

        Args:
            path: The destination under test.
            expected: Whether it selects GTiff.

        Test scenario:
            This predicate gates the sparse / tiled / BigTIFF creation options
            and the unwritten-block no-data warning, both GTiff-specific. It
            replaced a hardcoded `path is not None`, which conflated "written to
            disk" with "written as GTiff" -- true only while the driver was
            passed down explicitly.
        """
        assert _resolves_to_gtiff(path) is expected, (
            f"_resolves_to_gtiff({path!r}) should be {expected}"
        )

    @pytest.mark.parametrize(
        "path, error",
        [("out.zzz", DriverNotExistError), ("out.vrt", FileFormatNotSupportedError)],
        ids=["unknown-extension", "not-buildable"],
    )
    def test_an_unusable_extension_propagates_the_error(self, path, error):
        """An unusable extension raises rather than answering False.

        Args:
            path: The destination under test.
            error: The exception the resolver raises for it.

        Test scenario:
            Swallowing the error and returning False would silently skip the
            GTiff option set for a path that is going to fail moments later in
            the allocator anyway -- better to surface the real problem here.
            `.vrt` is the second case: GDAL reports DCAP_CREATE for VRT, but a
            VRT owns no pixel storage, so the catalog refuses it up front.
        """
        with pytest.raises(error):
            _resolves_to_gtiff(path)


class TestCreateOptionsBackCompat:
    """The new ``options`` threading must not change existing factory output."""

    def test_from_array_unchanged_default_compression(self, tmp_path: Path):
        """``from_array`` to disk still uses LZW (the historical default).

        Test scenario:
            With no ``options`` passed anywhere, a disk-backed ``from_array``
            keeps the historical ``COMPRESS=LZW`` creation option — the new ``options``
            parameter defaults to None and must not perturb existing callers.
        """
        path = tmp_path / "compat.tif"
        Dataset.from_array(
            np.ones((4, 4), dtype="float32"),
            path=str(path),
            geo_ref=GeoReference(top_left_corner=(0.0, 0.0), cell_size=1.0, epsg=4326),
        )
        info = gdal.Info(str(path))
        assert "COMPRESSION=LZW" in info.upper(), (
            f"existing from_array compression changed, gdalinfo:\n{info}"
        )

    def test_out_of_core_option_set_shape(self):
        """The module-level option set is the documented tiled / sparse / BigTIFF list.

        Test scenario:
            Guards the default option set against accidental edits — every out-of-core
            allocation depends on these exact keys being present.
        """
        joined = ";".join(OUT_OF_CORE_CREATION_OPTIONS)
        for key in ("TILED=YES", "SPARSE_OK=TRUE", "BIGTIFF=YES"):
            assert key in joined, f"{key} missing from OUT_OF_CORE_CREATION_OPTIONS"
