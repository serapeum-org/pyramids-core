"""`align` puts a store or a variable on the grid of another raster (#2147).

`spatial.align` is the method of a raster. A store has no band of its own, so it failed there, and
the result of a variable had lost its time axis.
"""

from __future__ import annotations

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._errors import CRSError
from pyramids.dataset import Dataset, GeoReference
from pyramids.netcdf import ExtraDimensions, NetCDF

pytestmark = pytest.mark.core


def _cube(cell_size: float, size: int, *, epsg: int = 4326, name: str = "t") -> NetCDF:
    """Three dates of a square grid whose corner is at `(0, 4)`."""
    return NetCDF.from_array(
        np.arange(3.0 * size * size, dtype="float32").reshape(3, size, size),
        geo_ref=GeoReference(
            top_left_corner=(0.0, 4.0), cell_size=cell_size, epsg=epsg
        ),
        variable_name=name,
        dims=ExtraDimensions(
            name="time",
            values=[0.0, 1.0, 2.0],
            attrs={"time": {"units": "days since 2001-01-01"}},
        ),
    )


@pytest.fixture
def fine() -> NetCDF:
    """Cells of size 1, with a unit, two grids and a series beside them."""
    cube = _cube(1.0, 4)
    cube.variables.set("t", cube.get_variable("t"), attrs={"units": "K"})
    cube.variables.set("half", cube.get_variable("t") * 0.5)
    return cube


@pytest.fixture
def coarse() -> NetCDF:
    """Cells of size 2 on the same area."""
    return _cube(2.0, 2, name="other")


def _raster() -> Dataset:
    """A plain raster on the coarse grid."""
    return Dataset.from_array(
        np.zeros((2, 2), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=2.0, epsg=4326),
    )


#: What a cube can be put on, made from the coarse cube.
TARGETS = {
    "a store": lambda coarse: coarse,
    "a variable": lambda coarse: coarse.get_variable("other"),
    "a raster": lambda coarse: _raster(),
}


@pytest.mark.parametrize("target", TARGETS)
class TestAlign:
    """The grid is that of the target, and all else is that of the source."""

    def test_a_store_has_each_variable_on_the_grid(self, target, fine, coarse):
        """With the cells that `spatial.align` gives for the variable alone."""
        result = fine.align(TARGETS[target](coarse))
        assert set(result.variable_names) == {"t", "half"}
        for name in ("t", "half"):
            variable = result.get_variable(name)
            alone = fine.get_variable(name).spatial.align(_raster())
            assert variable.geotransform == (0.0, 2.0, 0.0, 4.0, 0.0, -2.0)
            np.testing.assert_array_equal(variable.read_array(), alone.read_array())

    def test_a_variable_keeps_its_dates(self, target, fine, coarse):
        """`sel` and `interp_like` refused the result, for it had no time."""
        result = fine.get_variable("t").align(TARGETS[target](coarse))
        assert result.shape == (3, 2, 2)
        assert result.sel(time=1).shape == (1, 2, 2)
        last = result.sel(time="2001-01-03").read_array()
        assert last.squeeze().tolist() == [[37, 39], [45, 47]]
        assert result.interp_like(coarse.get_variable("other")).shape == (3, 2, 2)

    def test_it_says_what_the_source_said(self, target, fine, coarse, tmp_path):
        """The unit is that of the source, in memory and in a file."""
        fine.align(TARGETS[target](coarse)).to_file(tmp_path / "result.nc")
        saved = NetCDF.read_file(tmp_path / "result.nc")
        assert saved.metadata.variables["t"].unit == "K"
        assert saved.get_variable("t").sel(time="2001-01-02").shape == (1, 2, 2)


def test_two_stores_can_be_compared_after_it(fine, coarse):
    """It is why one aligns them, and what the message of `merge` asks for."""
    difference = fine.align(coarse).get_variable("t") - coarse.get_variable("other")
    assert difference.shape == (3, 2, 2)
    joined = NetCDF.merge([coarse, fine.align(coarse)])
    assert {"t", "half", "other"} <= set(joined.variable_names)


@pytest.mark.parametrize("kind", ["packed", "integer"])
@pytest.mark.parametrize("one", ["store", "variable"])
def test_only_the_grid_is_taken_from_the_target(one, kind):
    """With the type of a packed target a gap was 0, and a value was rounded or cut off."""
    values = np.full((4, 4), 101325.75)
    values[0, 0] = np.nan
    source = NetCDF.from_array(
        values,
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
        variable_name="pressure",
        no_data_value=np.nan,
    )
    target = Dataset.from_array(
        np.ones((6, 6), dtype="int16"),
        geo_ref=GeoReference(top_left_corner=(-1.0, 5.0), cell_size=1.0, epsg=4326),
    )
    if kind == "packed":
        target.bands.scale = [0.01]
    store = NetCDF.from_array(
        np.zeros((6, 6)),
        geo_ref=GeoReference(top_left_corner=(-1.0, 5.0), cell_size=1.0, epsg=4326),
        variable_name="base",
    )
    store.variables.set("target", target)
    result = (source if one == "store" else source.get_variable("pressure")).align(
        store.get_variable("target")
    )
    if one == "store":
        result = result.get_variable("pressure")
    expected = np.full((6, 6), np.nan)
    expected[1:5, 1:5] = values
    np.testing.assert_array_equal(result.read_array().squeeze(), expected)
    assert np.isnan(result.no_data_value[0])


@pytest.mark.parametrize("no_data", [None, -99])
@pytest.mark.parametrize("one", ["store", "variable"])
def test_cells_that_an_integer_source_does_not_cover_are_gaps(one, no_data, tmp_path):
    """They read as the offset of a packed variable when its type had no way to mark them."""
    counts = np.arange(1, 17, dtype="int16").reshape(4, 4)
    grid = GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326)
    source = NetCDF.from_array(
        counts, geo_ref=grid, variable_name="air", no_data_value=no_data
    )
    source._raster.GetRootGroup().OpenMDArray("air").SetScale(0.5)
    source._invalidate_caches()
    target = Dataset.from_array(
        np.ones((6, 6)),
        geo_ref=GeoReference(top_left_corner=(-1.0, 5.0), cell_size=1.0, epsg=4326),
    )
    if one == "store":
        source.align(target).to_file(tmp_path / "aligned.nc")
        result = NetCDF.read_file(tmp_path / "aligned.nc").get_variable("air")
    else:
        result = source.get_variable("air").align(target)
    cells = np.ma.asarray(result.read_array(masked=True)).squeeze()
    assert np.ma.getmaskarray(cells).sum() == 36 - 16
    np.testing.assert_array_equal(cells[1:5, 1:5], counts * 0.5)
    assert result.dtype[0] == ("float32" if no_data is None else "int16")


def test_a_store_in_another_crs_is_reprojected():
    """The target decides the CRS too."""
    metres = _cube(100_000.0, 4, epsg=3857)
    result = metres.align(_cube(0.5, 8))
    assert (result.epsg, result.get_variable("t").shape) == (4326, (3, 8, 8))


def test_the_method_is_passed_on(fine, coarse):
    """The mean of four cells is not the nearest one."""
    mean = fine.align(coarse, method="average").get_variable("t").read_array()
    assert mean[0].tolist() == [[2.5, 4.5], [10.5, 12.5]]
    with pytest.raises(ValueError, match="unknown"):
        fine.align(coarse, method="unknown")


def test_both_need_a_crs(fine):
    """None is assumed for a grid that declares none."""
    nowhere = NetCDF.from_array(
        np.ones((4, 4)),
        geo_ref=GeoReference(geo=(5e5, 1e3, 0.0, 4e6, 0.0, -1e3), epsg=None),
        variable_name="t",
    )
    with pytest.raises(CRSError):
        nowhere.align(fine)
    with pytest.raises(CRSError):
        fine.align(nowhere)


def test_a_store_without_a_grid_cannot_be_the_target(fine):
    """There is nothing to align onto, and the message says so."""
    store = gdal.GetDriverByName("MEM").CreateMultiDimensional("store")
    root = store.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    root.CreateMDArray("depth", [root.CreateDimension("n", None, None, 2)], number)
    with pytest.raises(ValueError, match="onto has none"):
        fine.align(NetCDF(store))


def test_the_step_is_recorded(fine, coarse):
    """In the history of the store, once."""
    assert str(fine.align(coarse).cf_history).count("align") == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda fine, coarse: fine.spatial.align(coarse),
        lambda fine, coarse: fine.spatial.align(coarse.get_variable("other")),
        lambda fine, coarse: fine.get_variable("t").spatial.align(coarse),
        lambda fine, coarse: _raster().spatial.align(coarse),
    ],
    ids=["store onto store", "store onto variable", "variable onto store", "raster"],
)
def test_the_method_of_a_raster_refuses_a_store(call, fine, coarse):
    """It works on bands, and a store has none. The message says what to do."""
    with pytest.raises(ValueError, match=r"get_variable\(<name>\)"):
        call(fine, coarse)
