"""`Dataset.read_file` surfaces a CF ``missing_value`` band attribute as ``no_data_value``.

GDAL promotes a CF ``_FillValue`` to the band's ``NoDataValue`` on both the netCDF and the
generic HDF5 driver, but it does **not** do the same for ``missing_value`` -- CF's other
no-data attribute. It exposes it in the *band's* metadata and leaves ``GetNoDataValue()``
at ``None``, so a product that declares its gap with ``missing_value`` read back
``no_data_value == (None,)`` and every consumer that masks on it treated the sentinel as
real data (#1839).

This is the band-level sibling of the ODIM_H5 ``what/nodata`` promotion in
:mod:`tests.dataset.test_read_file_odim_nodata` -- that sentinel lives in *dataset*
metadata under a convention-gated key, this one on the band under CF's own name.

The fixture ``tests/data/cf/cf_missing_value.h5`` is a 4x5 float32 miniature carrying the
attribute on the array. It was generated with::

    a = np.full((4, 5), -8888.0, dtype="float32")
    a[1, 1:4] = [10.0, 20.0, 30.0]
    with h5py.File(out, "w") as f:
        f.attrs["Conventions"] = np.bytes_(b"CF-1.8")
        d = f.create_dataset("precipitation", data=a)
        d.attrs["missing_value"] = np.float32(-8888.0)
        d.attrs["units"] = "mm"
        d.attrs["long_name"] = "precipitation amount"

It is committed rather than built per-test for the same reason the ODIM one is: ``h5py`` is a
``[lazy]``-feature conda dependency, absent from the bare-wheel env these `core` tests also
run in, while GDAL reads HDF5 natively -- so the fixture needs no writer at test time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from osgeo import gdal

from pyramids.dataset.dataset import Dataset

pytestmark = pytest.mark.core

FIXTURE = Path(__file__).parents[1] / "data" / "cf" / "cf_missing_value.h5"


class TestReadFileCfMissingValue:
    """`Dataset.read_file` on an HDF5 declaring ``missing_value``."""

    def test_it_surfaces_the_declared_sentinel(self):
        """The band reports the ``missing_value`` the file declares, not `None`."""
        dataset = Dataset.read_file(str(FIXTURE))
        assert dataset.no_data_value == (-8888.0,), (
            f"expected the declared sentinel -8888.0, got {dataset.no_data_value}"
        )

    def test_gdal_itself_leaves_the_band_unset(self):
        """The defect's precondition: GDAL exposes it as metadata but not as band nodata."""
        raw = gdal.Open(str(FIXTURE))
        band = raw.GetRasterBand(1)
        assert band.GetMetadata().get("missing_value") == "-8888", (
            "the fixture must carry missing_value in band metadata"
        )

    def test_a_masked_read_masks_the_sentinel(self):
        """With the sentinel promoted, `read_array(masked=True)` masks the gap cells."""
        dataset = Dataset.read_file(str(FIXTURE))
        masked = dataset.io.read_array(masked=True)
        assert int(np.ma.getmaskarray(masked).sum()) == 17, (
            f"17 of the 20 cells are the sentinel, got {np.ma.getmaskarray(masked).sum()}"
        )
