"""A CRS that is set on one variable reaches all that is made from it (#2176).

GDAL ignores a projection that is written on its view of a NetCDF array, and says nothing. Only the
number was kept in Python, so what reads the CRS from GDAL found none, or the one of the file.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base.crs import sr_from_epsg
from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf import NetCDF
from pyramids.netcdf.netcdf import NetCDFBase

pytestmark = pytest.mark.core

VALUES = np.arange(32.0).reshape(2, 4, 4)
#: It has no CRS, and axes in degrees.
DEGREES = "tests/data/netcdf/coards__5v__1d4-4d1__y-desc.nc"
#: Metres, in the zone that a test declares.
GRID = (500000.0, 1000.0, 0.0, 4000000.0, 0.0, -1000.0)
BOX = (500000.0, 3997000.0, 502000.0, 4000000.0)


def _store(epsg: int | None = None) -> NetCDF:
    return NetCDF.from_array(
        VALUES, geo_ref=GeoReference(geo=GRID, epsg=epsg), variable_name="t"
    )


def _file_from_the_south(path) -> NetCDF:
    """A file whose rows are stored from the south. They are read through a view that turns them."""
    grid = GeoReference(geo=(500000.0, 1000.0, 0.0, 3996000.0, 0.0, 1000.0), epsg=32637)
    NetCDF.from_array(
        VALUES[:, ::-1], geo_ref=grid, variable_name="t", path=path
    ).close()
    return NetCDF.read_file(path)


@pytest.fixture(params=["no CRS", "another CRS", "a file from the south"])
def variable(request, tmp_path):
    """A variable that is declared to be in EPSG:32636. All hold `VALUES`, from the north."""
    store = {
        "no CRS": _store,
        "another CRS": lambda: _store(32637),
        "a file from the south": lambda: _file_from_the_south(tmp_path / "source.nc"),
    }[request.param]()
    t = store.get_variable("t")
    t.spatial.set_crs(epsg=32636)
    return t


#: Each makes another raster, or a store, from a variable.
RESULTS = {
    "copy": lambda t: t.copy(),
    "astype": lambda t: t.analysis.astype("float32"),
    "where": lambda t: t.analysis.where(VALUES > 3),
    "apply": lambda t: t.analysis.apply(np.sqrt),
    "fillna": lambda t: t.analysis.fillna(0.0),
    "clip": lambda t: t.analysis.clip(1.0, 5.0),
    "round": lambda t: t.analysis.round(1),
    "arithmetic": lambda t: t + 1,
    "change_no_data_value": lambda t: t.bands.change_no_data_value(-1.0, -9999.0),
    "spatial.crop": lambda t: t.spatial.crop(bbox=BOX, epsg=32636),
    "crop": lambda t: t.crop(bbox=BOX, epsg=32636),
    "resample": lambda t: t.resample(500.0),
    "isel": lambda t: t.isel(**{t._band_dim_names[0]: 0}),
    "reduce": lambda t: t.reduce(t._band_dim_names[0], "mean"),
}


class TestWhatIsMadeFromTheVariable:
    """It is in the CRS that was set."""

    @pytest.mark.parametrize("name", RESULTS)
    def test_a_result(self, variable, name):
        """By its number, and by the WKT that GDAL has."""
        made = RESULTS[name](variable)
        assert made.epsg == 32636
        assert sr_from_epsg(32636).IsSame(made.raster.GetSpatialRef())
        right = RESULTS[name](_store(32636).get_variable("t"))
        np.testing.assert_array_equal(made.io.read_array(), right.io.read_array())

    def test_a_geotiff(self, variable, tmp_path):
        """And the variable still has it afterwards."""
        variable.io.to_file(str(tmp_path / "t.tif"))
        assert Dataset.read_file(tmp_path / "t.tif").epsg == 32636
        assert variable.epsg == 32636

    def test_a_cog(self, variable, tmp_path):
        """The same through the COG driver."""
        variable.cog.to_cog(str(tmp_path / "t.tif"))
        assert Dataset.read_file(tmp_path / "t.tif").epsg == 32636
        assert variable.epsg == 32636

    def test_a_netcdf_file(self, variable, tmp_path):
        """Reading it back gives the CRS that was set, and not the one of the source."""
        variable.io.to_file(str(tmp_path / "t.nc"))
        again = NetCDF.read_file(tmp_path / "t.nc")
        assert again.get_variable(again.variable_names[0]).epsg == 32636


class TestTheVariableItself:
    """All ways to set a CRS do the same."""

    @pytest.mark.parametrize(
        "set_it",
        [
            lambda t: t.spatial.set_crs(epsg=32636),
            lambda t: t.spatial.set_crs(crs=sr_from_epsg(32636).ExportToWkt()),
            lambda t: setattr(t, "epsg", 32636),
            lambda t: setattr(t, "crs", sr_from_epsg(32636).ExportToWkt()),
        ],
        ids=["set_crs(epsg)", "set_crs(crs)", "epsg =", "crs ="],
    )
    @pytest.mark.parametrize("before", [None, 32637])
    def test_it_has_the_number_and_the_wkt(self, set_it, before):
        """`crs` was empty, and `epsg =` did nothing."""
        t = _store(before).get_variable("t")
        set_it(t)
        assert t.epsg == 32636
        assert sr_from_epsg(32636).ExportToWkt() == t.crs
        assert t.copy().epsg == 32636

    def test_it_is_not_read_into_memory(self, tmp_path):
        """A large file is not loaded for a label."""
        t = _file_from_the_south(tmp_path / "source.nc").get_variable("t")
        t.spatial.set_crs(epsg=32636)
        assert t.raster.GetDriver().ShortName == "VRT"
        np.testing.assert_array_equal(t.read_array(), VALUES)

    def test_it_is_read_where_gdal_makes_no_vrt(self, tmp_path, monkeypatch):
        """So is a variable that uses a dimension twice, which GDAL cannot read a part of."""
        monkeypatch.setattr(NetCDFBase, "_put_in_vrt", lambda self: False)
        t = _file_from_the_south(tmp_path / "source.nc").get_variable("t")
        t.spatial.set_crs(epsg=32636)
        assert t.raster.GetDriver().ShortName == "MEM"
        assert t.copy().epsg == 32636
        np.testing.assert_array_equal(t.read_array(), VALUES)

    def test_the_file_is_let_go_once_it_is_read(self, tmp_path):
        """Windows deletes no file that is open, and the variable needs it no longer."""
        store = _file_from_the_south(tmp_path / "source.nc")
        t = store.get_variable("t")
        t.spatial.set_crs(epsg=32636)
        t.copy()
        store.close()
        (tmp_path / "source.nc").unlink()
        np.testing.assert_array_equal(t.read_array(), VALUES)

    def test_the_last_one_counts(self, variable):
        """Setting another one afterwards replaces it."""
        variable.spatial.set_crs(epsg=32635)
        assert (variable.epsg, variable.copy().epsg) == (32635, 32635)
        np.testing.assert_array_equal(variable.read_array(), VALUES)

    def test_the_cells_and_the_axes_stay(self, variable):
        """The variable keeps its values, its grid and its dimensions."""
        source = _store().get_variable("t")
        np.testing.assert_array_equal(variable.read_array(), VALUES)
        assert variable.geotransform == source.geotransform
        assert variable._band_dim_names == source._band_dim_names

    @pytest.mark.parametrize("before", [None, 32637])
    def test_an_empty_crs_takes_it_away(self, before):
        """Also the one that the file has."""
        t = _store(before).get_variable("t")
        t.spatial.set_crs(crs="")
        assert (t.epsg, t.crs) == (None, "")
        assert t.copy().epsg is None

    def test_an_empty_crs_counts_more_than_axes_in_degrees(self):
        """Axes in degrees make a variable EPSG:4326, until it is said to have no CRS."""
        t = NetCDF.read_file(DEGREES).get_variable("rhum")
        assert t.epsg == 4326
        t.spatial.set_crs(crs="")
        assert (t.epsg, t.crs) == (None, "")
        assert t.copy().epsg is None
        assert (t + 1).epsg is None

    def test_the_store_and_its_other_variables_stay(self):
        """A variable is an object of its own. `nc.spatial.set_crs` is for the whole store."""
        nc = _store(32637)
        nc.variables.set("u", nc.get_variable("t") * 2)
        nc.get_variable("t").spatial.set_crs(epsg=32636)
        found = [nc.epsg, nc.get_variable("t").epsg, nc.get_variable("u").epsg]
        assert found == [32637, 32637, 32637]
