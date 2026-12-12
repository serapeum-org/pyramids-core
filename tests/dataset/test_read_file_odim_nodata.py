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

from pyramids.dataset.dataset import Dataset, _odim_h5_no_data_value

pytestmark = pytest.mark.core

ODIM_GRANULE = str(
    Path(__file__).parents[1] / "data" / "odim" / "odim_h5_what_nodata.hdf5"
)
SENTINEL = 65535.0


class TestReadFileSurfacesTheDeclaredSentinel:
    """`Dataset.read_file` on an ODIM_H5 granule picks the sentinel out of its metadata."""

    def test_no_data_value_is_the_declared_sentinel(self):
        """`no_data_value` is the file's own ``what/nodata``, not `None` (#1801)."""
        ds = Dataset.read_file(ODIM_GRANULE)

        assert ds.no_data_value == (SENTINEL,), ds.no_data_value

    def test_the_granule_really_declares_it_in_metadata_only(self):
        """The sentinel reaches us through metadata -- GDAL's band API still reports nothing."""
        ds = Dataset.read_file(ODIM_GRANULE)
        metadata = ds.raster.GetMetadata()

        assert ds.raster.GetRasterBand(1).GetNoDataValue() is None
        assert metadata["dataset1_data1_what_nodata"] == "65535"
        assert metadata["Conventions"] == "ODIM_H5/V2_3"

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

    def test_several_declared_sentinels_are_ambiguous(self):
        """Multiple ``what_nodata`` keys give no basis to pair one with a band, so none is used."""
        metadata = {
            "Conventions": "ODIM_H5/V2_3",
            "dataset1_data1_what_nodata": "65535",
            "dataset2_data1_what_nodata": "255",
        }

        assert _odim_h5_no_data_value(metadata) is None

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
