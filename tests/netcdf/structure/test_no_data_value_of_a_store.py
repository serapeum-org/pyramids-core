"""The no-data value of a whole store reaches its variables (#2160).

A store has no bands of its own, so changing the ones it has changed nothing, without a word.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._errors import NoDataValueError, ReadOnlyError
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF

pytestmark = pytest.mark.core

GRID = GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=4326)


def _cells(first: float = -9999.0) -> np.ndarray:
    """Two steps with a gap in the first cell."""
    values = np.arange(1.0, 33.0).reshape(2, 4, 4)
    values[0, 0, 0] = first
    return values


@pytest.fixture
def store() -> NetCDF:
    """Two gridded variables, one of them in a group, and a series beside them."""
    made = NetCDF.from_array(
        _cells(),
        geo_ref=GRID,
        variable_name="t",
        no_data_value=-9999.0,
        dims=ExtraDimensions(name="time", values=[0.0, 1.0]),
    )
    made.variables.set("sensor/w", made.get_variable("t"), attrs={"units": "K"})
    root = made._raster.GetRootGroup()
    time = root.OpenMDArray("t").GetDimensions()[:1]
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    root.CreateMDArray("flag", time, number).Write(np.array([-9999.0, 5.0]))
    made._invalidate_caches()
    return made


def _told(nc: NetCDF) -> dict:
    """The no-data value and the first cell of each gridded variable."""
    return {
        name: (
            float(nc.get_variable(name).no_data_value[0]),
            float(nc.get_variable(name).read_array()[0, 0, 0]),
        )
        for name in ("t", "sensor/w")
    }


class TestChangeNoDataValue:
    """The label and the cells change, as for each variable on its own."""

    def test_every_variable_is_changed(self, store):
        """The other cells keep their values, and the store that was given is not touched."""
        made = store.bands.change_no_data_value(-1.0, -9999.0)
        assert _told(made) == {"t": (-1.0, -1.0), "sensor/w": (-1.0, -1.0)}
        for name in ("t", "sensor/w"):
            alone = store.get_variable(name).bands.change_no_data_value(-1.0, -9999.0)
            np.testing.assert_array_equal(
                made.get_variable(name).read_array(), alone.read_array()
            )
        assert _told(store) == {"t": (-9999.0, -9999.0), "sensor/w": (-9999.0, -9999.0)}

    def test_what_has_no_grid_is_carried_as_it_is(self, store):
        """-9999 is a value of the series, for all we know."""
        made = store.bands.change_no_data_value(-1.0, -9999.0)
        flag = made._raster.GetRootGroup().OpenMDArray("flag")
        assert flag.ReadAsArray().tolist() == [-9999.0, 5.0]
        assert made.get_variable("sensor/w")._variable_attrs["units"] == "K"

    def test_in_place(self, store):
        """The store itself changes and is returned, as for a raster."""
        assert store.bands.change_no_data_value(-1.0, -9999.0, inplace=True) is store
        assert _told(store) == {"t": (-1.0, -1.0), "sensor/w": (-1.0, -1.0)}

    def test_to_a_file(self, store, tmp_path):
        """What is returned reads the file."""
        made = store.bands.change_no_data_value(
            -1.0, -9999.0, path=tmp_path / "changed.nc"
        )
        expected = {"t": (-1.0, -1.0), "sensor/w": (-1.0, -1.0)}
        assert _told(made) == expected
        assert _told(NetCDF.read_file(tmp_path / "changed.nc")) == expected

    def test_a_packed_variable_stays_packed(self, store):
        """The no-data value is one of the counts, and so are the cells that are changed."""
        counts = NetCDF.from_array(
            _cells(-99.0).astype("int16"),
            geo_ref=GRID,
            variable_name="t",
            no_data_value=-99,
        )
        counts._raster.GetRootGroup().OpenMDArray("t").SetScale(0.5)
        counts._invalidate_caches()
        made = counts.bands.change_no_data_value(-1, -99).get_variable("t")
        raw = np.asarray(made.read_array(unpack=False))
        assert (raw.dtype, raw[0, 0, 0], raw[0, 0, 1]) == (np.int16, -1, 2)
        assert made.read_array()[0, 0, 1] == 1.0


class TestTheSetter:
    """`no_data_value =` changes the label only, as on a raster."""

    def test_it_reaches_every_variable(self, store, tmp_path):
        """Also in a copy and in a file."""
        store.no_data_value = -1.0
        store.to_file(tmp_path / "store.nc")
        for one in (store, store.copy(), NetCDF.read_file(tmp_path / "store.nc")):
            assert _told(one) == {"t": (-1.0, -9999.0), "sensor/w": (-1.0, -9999.0)}

    def test_none_takes_the_label_away(self, store):
        """Then no cell is a gap."""
        store.no_data_value = None
        assert store.get_variable("t").no_data_value[0] is None

    @pytest.mark.parametrize("value", [0.5, 300, -1, float("nan")])
    def test_a_value_that_does_not_fit_is_refused(self, value, store):
        """Before any variable is changed."""
        store.variables.set(
            "mask", store.get_variable("t").analysis.astype("uint8", no_data_value=0)
        )
        with pytest.raises(NoDataValueError, match="'mask' holds uint8"):
            store.no_data_value = value
        assert _told(store)["t"] == (-9999.0, -9999.0)

    def test_a_read_only_file_is_refused(self, store, tmp_path):
        """As for a raster."""
        store.to_file(tmp_path / "store.nc")
        with pytest.raises(ReadOnlyError):
            NetCDF.read_file(tmp_path / "store.nc").no_data_value = -1.0
