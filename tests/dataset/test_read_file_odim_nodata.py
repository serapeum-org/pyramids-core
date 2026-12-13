"""`Dataset.read_file` surfaces an ODIM_H5 granule's own ``what/nodata`` as ``no_data_value``.

GDAL's generic HDF5 driver does not know the ODIM_H5 convention (the EUMETNET OPERA radar
interchange format most European weather services publish composites in), so it never promotes
``/datasetN/dataM/what``'s ``nodata`` attribute to the band's ``NoDataValue``. It *does* flatten
the attribute into dataset metadata as ``datasetN_dataM_what_nodata``, which is what
:func:`~pyramids.dataset.dataset._odim_h5_no_data_value` reads (#1801).

Without it, a RADOLAN/RADKLIM granule read back ``no_data_value == (None,)`` while 45 % of its
pixels held the sentinel ``65535``, so every consumer that masks on ``no_data_value`` --
``read_array(masked=True)``, ``plot()``'s colour scale -- treated the sentinel as real
precipitation.

The fixture ``tests/data/odim/odim_h5_what_nodata.hdf5`` is a 4x5 uint16 miniature of that
layout, carrying the same attributes the real granule declares. It was generated with::

    a = np.full((4, 5), 65535, dtype="uint16")
    a[1, 1:4] = [10, 20, 30]
    with h5py.File(out, "w") as f:
        f.attrs["Conventions"] = np.bytes_(b"ODIM_H5/V2_3")
        data1 = f.create_group("dataset1").create_group("data1")
        data1.create_dataset("data", data=a)
        what = data1.create_group("what")
        what.attrs["quantity"] = "ACRR"
        what.attrs["gain"] = np.float64(0.1)
        what.attrs["offset"] = np.float64(0.0)
        what.attrs["nodata"] = np.float64(65535.0)
        what.attrs["undetect"] = np.float64(0.0)

It is committed rather than built per-test on purpose: ``h5py`` is a ``[lazy]``-feature conda
dependency, absent from the bare-wheel env these `core` tests also run in, while GDAL reads
HDF5 natively -- so the fixture needs no writer at test time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.dataset.dataset import Dataset, _odim_h5_no_data_value

pytestmark = pytest.mark.core

ODIM_GRANULE = str(
    Path(__file__).parents[1] / "data" / "odim" / "odim_h5_what_nodata.hdf5"
)
ODIM_MULTI = str(
    Path(__file__).parents[1] / "data" / "odim" / "odim_h5_multi_dataset.hdf5"
)
SENTINEL = 65535.0


class TestReadFileSurfacesTheDeclaredSentinel:
    """`Dataset.read_file` on an ODIM_H5 granule picks the sentinel out of its metadata."""

    def test_no_data_value_is_the_declared_sentinel(self):
        """`no_data_value` is the file's own ``what/nodata``, not `None` (#1801)."""
        ds = Dataset.read_file(ODIM_GRANULE)

        assert ds.no_data_value == (SENTINEL,), ds.no_data_value

    def test_metadata_is_where_the_sentinel_comes_from(self):
        """The granule declares it in metadata; GDAL's own HDF5 driver never promotes it."""
        ds = Dataset.read_file(ODIM_GRANULE)
        metadata = ds.raster.GetMetadata()

        assert metadata["dataset1_data1_what_nodata"] == "65535"
        assert metadata["Conventions"] == "ODIM_H5/V2_3"

    def test_the_band_is_stamped_so_gdal_itself_honours_it(self):
        """Reading also writes the sentinel onto the band, so GDAL-side consumers agree."""
        ds = Dataset.read_file(ODIM_GRANULE)

        assert ds.raster.GetRasterBand(1).GetNoDataValue() == SENTINEL

    def test_stats_excludes_the_sentinel(self):
        """`analysis.stats()` asks GDAL for band statistics, so it must skip the gap cells."""
        ds = Dataset.read_file(ODIM_GRANULE)

        stats = ds.analysis.stats().to_dict("records")[0]

        assert (stats["min"], stats["max"], stats["mean"]) == (10.0, 30.0, 20.0), stats

    def test_an_export_carries_the_sentinel_on_its_band(self, tmp_path):
        """`io.to_file` goes through `CreateCopy`, which copies the *band's* sentinel.

        Asserted through raw GDAL rather than `Dataset.read_file`: the ODIM metadata keys ride
        along into the GeoTIFF, so re-reading through pyramids would re-derive the sentinel and
        pass even with a nodata-less band. Any other tool (gdalinfo, QGIS) sees only the band.
        """
        out = tmp_path / "exported.tif"

        Dataset.read_file(ODIM_GRANULE).io.to_file(str(out))

        exported = gdal.Open(str(out))
        assert exported.GetRasterBand(1).GetNoDataValue() == SENTINEL

    def test_reading_the_granule_writes_a_pam_sidecar(self, tmp_path):
        """Stamping the band persists through a PAM sidecar -- a known, accepted artifact.

        GDAL writes `<granule>.hdf5.aux.xml` beside the file because a band sentinel was set.
        It cannot be suppressed from `Dataset.__init__`: PAM is decided when the dataset is
        opened, and by then it already is. `analysis.stats()` writes the same sidecar for any
        raster today, so this is consistent rather than new. Pinned so that if the artifact
        ever stops appearing -- or starts appearing for non-ODIM rasters -- a test says so.
        """
        granule = tmp_path / "copy.hdf5"
        granule.write_bytes(Path(ODIM_GRANULE).read_bytes())

        assert Dataset.read_file(str(granule)).no_data_value == (SENTINEL,)

        sidecars = sorted(
            p.name for p in tmp_path.iterdir() if p.name.endswith(".aux.xml")
        )
        assert sidecars == ["copy.hdf5.aux.xml"], sidecars

    def test_a_plain_raster_read_writes_no_sidecar(self, tmp_path):
        """The artifact is confined to granules that get stamped; an ordinary read is clean."""
        plain = tmp_path / "plain.tif"
        plain.write_bytes(
            (Path(__file__).parents[1] / "data" / "acc4000.tif").read_bytes()
        )

        assert Dataset.read_file(str(plain)).no_data_value is not None

        sidecars = [p.name for p in tmp_path.iterdir() if p.name.endswith(".aux.xml")]
        assert sidecars == [], sidecars

    def test_masked_read_masks_the_sentinel(self):
        """`read_array(masked=True)` now masks the sentinel cells -- DoD item 3 of #1801."""
        ds = Dataset.read_file(ODIM_GRANULE)

        array = ds.io.read_array(masked=True)

        assert int(np.ma.getmaskarray(array).sum()) == 17

    def test_the_real_values_survive_unmasked(self):
        """Only the sentinel is masked; the three real ACRR cells stay readable."""
        ds = Dataset.read_file(ODIM_GRANULE)

        array = ds.io.read_array(masked=True)

        assert array.compressed().tolist() == [10, 20, 30]

    def test_the_declared_dtype_is_unsigned(self):
        """The sentinel sits inside `uint16`, so no `< 0` guard could ever have caught it."""
        ds = Dataset.read_file(ODIM_GRANULE)

        assert ds.dtype == ["uint16"]


def _mem_raster(
    band_nodata: list[float | None], metadata: dict[str, str]
) -> gdal.Dataset:
    """An in-memory raster with per-band sentinels and dataset-level metadata.

    Args:
        band_nodata: One entry per band -- a sentinel to declare, or `None` to leave the
            band's `NoDataValue` unset the way GDAL's HDF5 driver leaves an ODIM band.
        metadata: Dataset-level metadata to stamp on, standing in for the flattened
            ODIM_H5 attributes.

    Returns:
        gdal.Dataset: The open MEM dataset, ready to wrap in a `Dataset`.
    """
    src = gdal.GetDriverByName("MEM").Create(
        "", 2, 2, len(band_nodata), gdal.GDT_UInt16
    )
    for index, sentinel in enumerate(band_nodata, start=1):
        if sentinel is not None:
            src.GetRasterBand(index).SetNoDataValue(sentinel)
    src.SetMetadata(metadata)
    return src


class TestTheFallbackIsPerBandAndOnlyFillsGaps:
    """The fallback fills the bands GDAL left unset and leaves the others as they are."""

    def test_only_the_bands_without_a_sentinel_are_filled(self):
        """A band that declares its own sentinel keeps it; the unset ones take the ODIM value."""
        src = _mem_raster(
            [None, 7.0, None],
            {"Conventions": "ODIM_H5/V2_3", "dataset1_data1_what_nodata": "65535"},
        )

        no_data_value = Dataset(src).no_data_value

        assert no_data_value == (SENTINEL, 7.0, SENTINEL), no_data_value

    def test_these_rasters_resolve_through_the_no_path_fallback(self):
        """Names why the in-memory cases resolve at all: a `MEM` handle has no subdataset path.

        `_odim_h5_no_data_value` pairs a sentinel by group path whenever the description carries
        one, and only falls back to "one declared key is unambiguous" when it does not. A `MEM`
        raster's `GetDescription()` is empty, so every test in this class takes that fallback --
        the only place in the suite that does. If the fallback were dropped, these would break
        rather than the ODIM fixtures, so the dependency is worth stating.
        """
        src = _mem_raster(
            [None],
            {"Conventions": "ODIM_H5/V2_3", "dataset1_data1_what_nodata": "65535"},
        )

        assert "://" not in src.GetDescription(), src.GetDescription()
        assert Dataset(src).no_data_value == (SENTINEL,)

    def test_a_fully_declared_raster_is_left_untouched(self):
        """Every band already having a sentinel short-circuits the lookup, ODIM keys or not."""
        src = _mem_raster(
            [1.0, 2.0],
            {"Conventions": "ODIM_H5/V2_3", "dataset1_data1_what_nodata": "65535"},
        )

        no_data_value = Dataset(src).no_data_value

        assert no_data_value == (1.0, 2.0), no_data_value

    def test_a_non_odim_raster_with_a_gap_keeps_the_gap(self):
        """A band with no sentinel stays `None` when the file is not an ODIM_H5 granule."""
        src = _mem_raster([None], {"Conventions": "CF-1.8"})

        no_data_value = Dataset(src).no_data_value

        assert no_data_value == (None,), no_data_value

    def test_a_raster_with_no_metadata_at_all_keeps_the_gap(self):
        """The common case -- a plain raster with neither sentinel nor metadata -- is unchanged."""
        src = _mem_raster([None], {})

        no_data_value = Dataset(src).no_data_value

        assert no_data_value == (None,), no_data_value


class TestOdimNoDataValueHelper:
    """`_odim_h5_no_data_value` reads the sentinel only from a granule that declares one."""

    def test_an_odim_granule_yields_its_sentinel(self):
        """A `Conventions: ODIM_H5/*` granule with one ``what_nodata`` key yields that value."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
        }

        assert _odim_h5_no_data_value(metadata) == SENTINEL

    def test_a_later_odim_version_still_matches(self):
        """The gate is the `ODIM_H5/` prefix, not one exact version string."""
        metadata = {"Conventions": "ODIM_H5/V2_4", "dataset1_data1_what_nodata": "255"}

        assert _odim_h5_no_data_value(metadata) == 255.0

    def test_a_non_odim_file_is_left_alone(self):
        """A non-ODIM HDF5 is out of scope even if it happens to carry a matching key."""
        metadata = {"Conventions": "CF-1.8", "dataset1_data1_what_nodata": "65535"}

        assert _odim_h5_no_data_value(metadata) is None

    def test_no_conventions_key_is_left_alone(self):
        """Metadata without `Conventions` never triggers the fallback."""
        assert _odim_h5_no_data_value({"dataset1_data1_what_nodata": "65535"}) is None

    def test_an_odim_granule_without_the_key_yields_nothing(self):
        """`what/nodata` is optional in ODIM_H5; absent means no sentinel to surface."""
        assert _odim_h5_no_data_value({"Conventions": "ODIM_H5/V2_3"}) is None

    def test_several_sentinels_are_paired_by_the_subdataset_path(self):
        """With several keys, the open subdataset's own group path selects its sentinel (#1801, M2)."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
            "dataset2_data1_what_nodata": "255",
        }

        first = _odim_h5_no_data_value(metadata, 'HDF5:"x.hdf5"://dataset1/data1/data')
        second = _odim_h5_no_data_value(metadata, 'HDF5:"x.hdf5"://dataset2/data1/data')

        assert (first, second) == (SENTINEL, 255.0), (first, second)

    def test_several_sentinels_without_a_subdataset_path_stay_ambiguous(self):
        """A whole-file open names no group, so several keys genuinely cannot be paired."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
            "dataset2_data1_what_nodata": "255",
        }

        assert _odim_h5_no_data_value(metadata, "") is None

    def test_several_sentinels_none_matching_the_path_stay_ambiguous(self):
        """A path that matches no declared key yields nothing rather than an arbitrary pick."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
            "dataset2_data1_what_nodata": "255",
        }

        assert (
            _odim_h5_no_data_value(metadata, 'HDF5:"x.hdf5"://dataset9/data1/data')
            is None
        )

    def test_a_path_with_no_group_segment_stays_ambiguous(self):
        """A description whose path is only the array name yields no prefix to match on."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
            "dataset2_data1_what_nodata": "255",
        }

        assert _odim_h5_no_data_value(metadata, 'HDF5:"f.hdf5"://data') is None

    def test_a_trailing_slash_in_the_path_still_pairs(self):
        """`strip("/")` absorbs a trailing separator, so the group prefix is unchanged."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
            "dataset2_data1_what_nodata": "255",
        }

        paired = _odim_h5_no_data_value(
            metadata, 'HDF5:"f.hdf5"://dataset1/data1/data/'
        )

        assert paired == SENTINEL, paired

    def test_a_single_sentinel_is_not_handed_to_another_dataset_group(self):
        """One declared key belongs to its own `datasetN`, not to whichever band is open."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
        }

        other = _odim_h5_no_data_value(metadata, 'HDF5:"f.hdf5"://dataset2/data1/data')

        assert other is None, other

    def test_a_single_sentinel_is_not_handed_to_another_data_group(self):
        """The pairing is the whole group path, so `dataset1/quality1` is not `dataset1/data1`."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
        }

        other = _odim_h5_no_data_value(
            metadata, 'HDF5:"f.hdf5"://dataset1/quality1/data'
        )

        assert other is None, other

    def test_a_single_sentinel_still_pairs_with_its_own_group(self):
        """The common one-quantity granule keeps resolving through the group path."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
        }

        own = _odim_h5_no_data_value(metadata, 'HDF5:"f.hdf5"://dataset1/data1/data')

        assert own == SENTINEL, own

    def test_a_single_sentinel_needs_no_path(self):
        """One declared key is unambiguous on its own, as the single-composite granule shows."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
        }

        assert _odim_h5_no_data_value(metadata, "") == SENTINEL

    def test_an_unparseable_sentinel_is_ignored(self):
        """A non-numeric ``what_nodata`` is ignored rather than raised out of the constructor."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "nan-ish",
        }

        assert _odim_h5_no_data_value(metadata) is None

    def test_undetect_is_not_treated_as_nodata(self):
        """``what/undetect`` is measured-zero, a different concept -- out of scope for #1801."""
        metadata = {"Conventions": "ODIM_H5/V2_3", "dataset1_data1_what_undetect": "0"}

        assert _odim_h5_no_data_value(metadata) is None

    def test_an_empty_conventions_value_is_left_alone(self):
        """An empty `Conventions` fails the prefix gate rather than matching everything."""
        metadata = {"Conventions": "", "dataset1_data1_what_nodata": "65535"}

        assert _odim_h5_no_data_value(metadata) is None

    def test_a_non_string_conventions_value_does_not_raise(self):
        """A non-string `Conventions` is coerced for the prefix test, never raised through."""
        metadata = {"Conventions": 123, "dataset1_data1_what_nodata": "65535"}

        assert _odim_h5_no_data_value(metadata) is None


class TestAMultiDatasetGranuleResolvesPerSubdataset:
    """Each subdataset of a multi-quantity ODIM granule gets its own declared sentinel."""

    @pytest.mark.parametrize(
        "subdataset, expected",
        [("dataset1", SENTINEL), ("dataset2", 255.0)],
    )
    def test_each_subdataset_reports_its_own_sentinel(self, subdataset, expected):
        """Both subdatasets see both keys in metadata; the group path picks the right one."""
        path = f'HDF5:"{ODIM_MULTI}"://{subdataset}/data1/data'

        assert Dataset.read_file(path).no_data_value == (expected,), subdataset

    def test_both_subdatasets_really_do_see_both_keys(self):
        """Pins the reason the single-key shortcut was not enough on this shape."""
        path = f'HDF5:"{ODIM_MULTI}"://dataset1/data1/data'

        metadata = Dataset.read_file(path).raster.GetMetadata()
        declared = sorted(k for k in metadata if k.endswith("_what_nodata"))

        assert declared == [
            "dataset1_data1_what_nodata",
            "dataset2_data1_what_nodata",
        ], declared

    def test_the_masked_read_uses_the_subdataset_sentinel(self):
        """`dataset2` masks its own 255 cells, not `dataset1`'s 65535."""
        path = f'HDF5:"{ODIM_MULTI}"://dataset2/data1/data'

        array = Dataset.read_file(path).io.read_array(masked=True)

        assert int(np.ma.getmaskarray(array).sum()) == 17
        assert array.compressed().tolist() == [20, 20, 20]
