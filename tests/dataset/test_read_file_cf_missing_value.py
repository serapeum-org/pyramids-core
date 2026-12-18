"""`Dataset.read_file` surfaces a CF `missing_value` band attribute as `no_data_value`.

CF names a gap two ways, `_FillValue` and `missing_value`, and which one GDAL promotes to the
band's `NoDataValue` depends on the driver: the netCDF driver promotes both, while the generic
HDF5 driver promotes `_FillValue` only and leaves `missing_value` in the *band's* metadata with
`GetNoDataValue()` at `None`. So an HDF5 that declares its gap with `missing_value` read back
`no_data_value == (None,)` and every consumer that masks on it treated the sentinel as real
data (#1839). That driver asymmetry is the whole reason the promotion exists, which is why the
precondition test below asserts the driver it is scoped to.

This is the band-level sibling of the ODIM_H5 `what/nodata` promotion in
`tests.dataset.test_read_file_odim_nodata` -- that sentinel lives in *dataset* metadata under a
convention-gated key, this one on the band under CF's own name.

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

from pyramids.dataset.dataset import Dataset, _cf_missing_value

pytestmark = pytest.mark.core

FIXTURE = Path(__file__).parents[1] / "data" / "cf" / "cf_missing_value.h5"


@pytest.fixture
def granule(tmp_path):
    """A pristine copy of the fixture, so no PAM sidecar from an earlier run can mask the fix.

    Reading the granule makes GDAL persist `<name>.h5.aux.xml` carrying the stamped
    `NoDataValue`. On the next read GDAL honours that sidecar, the band arrives with its
    no-data already set, and the promotion under test never executes -- the test would keep
    passing while covering nothing. Copying per test keeps every run a first run; measured,
    the two stamping lines go from uncovered to covered once the sidecar is gone.
    """
    copied = tmp_path / "copy.h5"
    copied.write_bytes(FIXTURE.read_bytes())
    return copied


class TestReadFileCfMissingValue:
    """`Dataset.read_file` on an HDF5 declaring ``missing_value``."""

    def test_it_surfaces_the_declared_sentinel(self, granule):
        """The band reports the ``missing_value`` the file declares, not `None`."""
        dataset = Dataset.read_file(str(granule))
        assert dataset.no_data_value == (-8888.0,), (
            f"expected the declared sentinel -8888.0, got {dataset.no_data_value}"
        )

    def test_gdal_itself_leaves_the_band_unset(self, granule):
        """The precondition, for this driver: band metadata holds it, the band does not.

        Scoped to the generic HDF5 driver on purpose -- GDAL's netCDF driver *does* promote
        `missing_value`, so this asymmetry is the whole reason the promotion exists. If the
        HDF5 driver ever starts promoting it too this fails, which is the signal that
        `Dataset.__init__` no longer needs to.
        """
        raw = gdal.Open(str(granule))
        assert raw.GetDriver().ShortName == "HDF5Image", (
            f"this precondition is driver-specific, got {raw.GetDriver().ShortName}"
        )
        band = raw.GetRasterBand(1)
        assert band.GetMetadata().get("missing_value") == "-8888", (
            "the fixture must carry missing_value in band metadata"
        )
        assert band.GetNoDataValue() is None, (
            f"GDAL promoted it unaided -- this code is now redundant: {band.GetNoDataValue()}"
        )

    def test_a_masked_read_masks_the_sentinel(self, granule):
        """With the sentinel promoted, `read_array(masked=True)` masks the gap cells."""
        dataset = Dataset.read_file(str(granule))
        masked = dataset.io.read_array(masked=True)
        assert int(np.ma.getmaskarray(masked).sum()) == 17, (
            f"17 of the 20 cells are the sentinel, got {np.ma.getmaskarray(masked).sum()}"
        )

    def test_the_sentinel_reaches_the_band_not_just_the_attribute(self, granule):
        """The stamp lands on GDAL's band, so consumers that bypass `no_data_value` agree."""
        dataset = Dataset.read_file(str(granule))
        band = dataset.raster.GetRasterBand(1)
        assert band.GetNoDataValue() == -8888.0, (
            f"the band itself must carry the sentinel, got {band.GetNoDataValue()}"
        )

    def test_a_raster_declaring_none_is_untouched(self, tmp_path):
        """A raster whose band already declares a sentinel is left exactly as GDAL read it.

        Its one band carries a no-data value, so the promotion block does not run at all --
        the `any(value is None ...)` guard is already false. The skip branch *inside* the
        loop is covered by band 3 of `test_it_promotes_per_band_across_a_mixed_raster`.
        """
        plain = tmp_path / "plain.tif"
        plain.write_bytes(
            (Path(__file__).parents[1] / "data" / "acc4000.tif").read_bytes()
        )
        dataset = Dataset.read_file(str(plain))
        assert dataset.no_data_value == pytest.approx((-3.4028230607370965e38,)), (
            f"a plain raster must keep its own nodata, got {dataset.no_data_value}"
        )

    def test_it_promotes_per_band_across_a_mixed_raster(self, tmp_path):
        """Each band is judged on its own: one already set, one promoted, one declaring nothing.

        Band 1 carries its own no-data, band 2 declares `missing_value`, and band 3 declares
        nothing, so the loop promotes exactly one band and takes its skip edge for each of the
        two reasons in turn. Band 2 is the one that matters: GDAL numbers bands from 1 while
        the no-data list is indexed from 0, so a promotion landing on any band but the first
        is what exercises that mapping -- an off-by-one would put the sentinel on band 1 or
        raise, and a single-band fixture could not tell.

        A VRT is the carrier because GTiff stores a single no-data for the whole file: setting
        band 1's would set every band's and the mixed state could not be expressed.
        """
        base = tmp_path / "base.tif"
        raster = gdal.GetDriverByName("GTiff").Create(
            str(base), 4, 4, 3, gdal.GDT_Float32
        )
        for index in (1, 2, 3):
            raster.GetRasterBand(index).WriteArray(
                np.full((4, 4), float(index), dtype="float32")
            )
        raster.FlushCache()
        raster = None

        def _band(index: int, inner: str) -> str:
            return (
                f'  <VRTRasterBand band="{index}" dataType="Float32">\n'
                f"    {inner}<SimpleSource>"
                f'<SourceFilename relativeToVRT="0">{base}</SourceFilename>\n'
                f"    <SourceBand>{index}</SourceBand></SimpleSource>\n"
                "  </VRTRasterBand>"
            )

        vrt = tmp_path / "mixed.vrt"
        vrt.write_text(
            '<VRTDataset rasterXSize="4" rasterYSize="4">\n'
            + _band(1, "<NoDataValue>-1</NoDataValue>\n    ")
            + "\n"
            + _band(
                2,
                '<Metadata><MDI key="missing_value">-8888</MDI></Metadata>\n    ',
            )
            + "\n"
            + _band(3, "")
            + "\n</VRTDataset>\n"
        )

        dataset = Dataset.read_file(str(vrt))

        assert dataset.no_data_value == (-1.0, -8888.0, None), (
            "band 1 keeps its own, band 2 is promoted, band 3 stays unset, got "
            f"{dataset.no_data_value}"
        )

    @pytest.mark.parametrize(
        "gdal_type, type_name, sentinel",
        [
            (gdal.GDT_Int64, "Int64", -9999),
            (gdal.GDT_UInt64, "UInt64", 9999),
        ],
    )
    def test_it_stamps_a_64_bit_integer_band(
        self, tmp_path, gdal_type, type_name, sentinel
    ):
        """A 64-bit integer band is stamped through its own accessor, not the float one.

        The GDAL Python binding routes `GDT_Int64` / `GDT_UInt64` bands to
        `SetNoDataValueAsInt64` / `AsUInt64`, and the plain `SetNoDataValue` raises for them
        rather than falling back -- so stamping such a band with a float aborts the read of a
        file that opens fine without the promotion. These types are first-class here, so the
        promotion has to dispatch the way `_Spatial` already does.
        """
        base = tmp_path / "base.tif"
        raster = gdal.GetDriverByName("GTiff").Create(str(base), 4, 4, 1, gdal_type)
        raster.GetRasterBand(1).WriteArray(np.arange(16).reshape(4, 4).astype("int64"))
        raster.FlushCache()
        raster = None

        vrt = tmp_path / f"{type_name}.vrt"
        vrt.write_text(
            '<VRTDataset rasterXSize="4" rasterYSize="4">\n'
            f'  <VRTRasterBand band="1" dataType="{type_name}">\n'
            f'    <Metadata><MDI key="missing_value">{sentinel}</MDI></Metadata>\n'
            f'    <SimpleSource><SourceFilename relativeToVRT="0">{base}</SourceFilename>\n'
            "    <SourceBand>1</SourceBand></SimpleSource>\n"
            "  </VRTRasterBand>\n</VRTDataset>\n"
        )

        dataset = Dataset.read_file(str(vrt))

        assert dataset.no_data_value == (sentinel,), (
            f"a {type_name} band must be stamped with {sentinel}, got {dataset.no_data_value}"
        )
        assert dataset.raster.GetRasterBand(1).GetNoDataValue() == sentinel, (
            f"the {type_name} band itself must carry the sentinel"
        )


class TestCfMissingValueHelper:
    """`_cf_missing_value` reads one band's declared sentinel."""

    @pytest.mark.parametrize(
        "metadata, expected",
        [
            ({"missing_value": "-8888"}, -8888.0),
            ({"missing_value": "-8888.5", "units": "mm"}, -8888.5),
            ({"units": "mm"}, None),
            ({}, None),
            ({"missing_value": "-8888 -9999"}, None),
            ({"missing_value": "{-8888,-9999}"}, None),
            ({"missing_value": "not-a-number"}, None),
            ({"missing_value": ""}, None),
        ],
    )
    def test_it_parses_only_a_single_numeric_sentinel(self, metadata, expected):
        """A lone numeric value is taken; absent, vector and non-numeric yield `None`."""
        assert _cf_missing_value(metadata) == expected, (
            f"{metadata!r} should give {expected}, got {_cf_missing_value(metadata)}"
        )
