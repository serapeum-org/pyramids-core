"""What the methods of a raster do on a whole NetCDF store (#2161).

One that changes the data or the grid works on every variable. One that gives an array, a table or a
file needs one variable, and says so. Before, most of them failed somewhere inside, and some answered
with an empty table.
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from osgeo import gdal
from shapely.geometry import box

from pyramids.dataset import Dataset
from pyramids.netcdf import ExtraDimensions, GeoReference, NetCDF
from pyramids.netcdf.netcdf import NetCDFBase

pytestmark = pytest.mark.core

DATA = Path(__file__).parents[2] / "data" / "netcdf"
GRID = GeoReference(geo=(0.0, 1.0, 0.0, 6.0, 0.0, -1.0), epsg=4326)
VALUES = np.random.default_rng(0).uniform(1.0, 50.0, (4, 6, 6))


def _store(values: np.ndarray = VALUES) -> NetCDF:
    """Two variables on one grid with four dates, a gap in each, and a series beside them."""
    values = values.copy()
    values[0, 0, 0] = -9999.0
    store = NetCDF.from_array(
        values,
        geo_ref=GRID,
        variable_name="t",
        no_data_value=-9999.0,
        dims=ExtraDimensions(
            name="time",
            values=[3.0, 1.0, 2.0, 0.0],
            attrs={"time": {"units": "days since 2001-01-01"}},
        ),
    )
    store.variables.set(
        "u", store.get_variable("t"), attrs={"units": "K", "long_name": "Temperature"}
    )
    root = store._raster.GetRootGroup()
    number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    place = root.CreateDimension("station", None, None, 2)
    root.CreateMDArray("height", [place], number).Write(np.array([10.0, 20.0]))
    store._invalidate_caches()
    return store


def _raster() -> Dataset:
    return Dataset.from_array(VALUES[0], geo_ref=GRID)


BASIN = gpd.GeoDataFrame(geometry=[box(1, 1, 4, 4)], crs=4326)
#: What works on a store: `(engine and method, a call of it)`.
ON_EVERY_VARIABLE = {
    "analysis.apply": lambda one: one.analysis.apply(np.sqrt),
    "analysis.astype": lambda one: one.analysis.astype("float32"),
    "analysis.clip": lambda one: one.analysis.clip(5.0, 30.0),
    "analysis.combine": lambda one: one.analysis.combine(_raster(), np.add),
    "analysis.fill_domain": lambda one: one.analysis.fill_domain(3.0),
    "analysis.fillna": lambda one: one.analysis.fillna(0.0),
    "analysis.round": lambda one: one.analysis.round(1),
    "bands.change_no_data_value": lambda one: one.bands.change_no_data_value(
        -1.0, -9999.0
    ),
    "selection.sortby": lambda one: one.selection.sortby("time"),
}
#: Works on a store as the method of the store itself.
AS_THE_STORE = {
    "spatial.crop": (
        lambda one: one.spatial.crop(BASIN),
        lambda one: one.crop(BASIN),
    ),
    "spatial.resample": (
        lambda one: one.spatial.resample(2.0),
        lambda one: one.resample(2.0),
    ),
    "spatial.to_crs": (
        lambda one: one.spatial.to_crs(3857),
        lambda one: one.to_crs(3857),
    ),
    "spatial.align": (
        lambda one: one.spatial.align(_raster()),
        lambda one: one.align(_raster()),
    ),
}
#: Works on a store in a way of its own, or is about its file or its grid.
OTHERS = {
    "analysis.animate",
    "analysis.plot",
    "analysis.sieve",
    "cell.rowcol",
    "cell.xy",
    "glyph.animate",
    "glyph.plot",
    "io.to_dataframe",
    "io.to_file",
    "io.write_lock",
    "io.write_target",
    "spatial.set_crs",
    "spatial.wrap_longitude",
}
RASTER_ENGINES = (
    "analysis",
    "bands",
    "cell",
    "cog",
    "georef",
    "glyph",
    "io",
    "spatial",
    "terrain",
    "vector",
)


def _methods() -> list[str]:
    """Every public method of every raster engine, as a store has it."""
    return [
        f"{engine}.{name}"
        for engine in RASTER_ENGINES
        for name in dir(type(getattr(_store(), engine)))
        if not name.startswith("_")
        and inspect.isfunction(
            inspect.getattr_static(type(getattr(_store(), engine)), name)
        )
    ]


@pytest.mark.parametrize(
    "method",
    sorted(set(_methods()) - {*ON_EVERY_VARIABLE, *AS_THE_STORE, *OTHERS}),
)
def test_the_rest_needs_one_variable_and_says_so(method):
    """A new method is among these until it says that it works on a store."""
    engine, _, name = method.partition(".")
    advice = rf"^{name}\(\) .*nc\.get_variable\('t'\)\.{engine}\.{name}\("
    call = getattr(getattr(_store(), engine), name)
    with pytest.raises(ValueError, match=advice):
        call()


@pytest.mark.parametrize("method", ON_EVERY_VARIABLE)
class TestOnEveryVariable:
    """The result is the store of what each variable gives on its own."""

    def test_the_values(self, method):
        """With the dates, and the variable that has no grid as it was."""
        store = _store()
        made = ON_EVERY_VARIABLE[method](store)
        assert isinstance(made, NetCDFBase)
        assert set(made.variable_names) == {"t", "u", "height"}
        for name in ("t", "u"):
            alone = ON_EVERY_VARIABLE[method](store.get_variable(name))
            whole = made.get_variable(name)
            assert whole.shape == alone.shape == (4, 6, 6)
            np.testing.assert_allclose(
                np.asarray(whole.read_array(), "float64"),
                np.asarray(alone.read_array(), "float64"),
            )
            assert whole._band_dim_names == ("time",) or whole._band_dim_names == [
                "time"
            ]
        height = made._raster.GetRootGroup().OpenMDArray("height")
        assert height.ReadAsArray().tolist() == [10.0, 20.0]

    def test_the_gaps_stay_gaps(self, method, tmp_path):
        """Unless they were filled. The file says the same."""
        made = ON_EVERY_VARIABLE[method](_store())
        made.to_file(tmp_path / "made.nc")
        for one in (made, NetCDF.read_file(tmp_path / "made.nc")):
            variable = one.get_variable("t")
            gaps = int(np.ma.getmaskarray(variable.read_array(masked=True)).sum())
            assert gaps == (0 if method == "analysis.fillna" else 1)

    def test_what_is_said_of_the_values(self, method):
        """`apply` and `combine` may give another quantity, and the rest does not."""
        said = ON_EVERY_VARIABLE[method](_store()).get_variable("u")._variable_attrs
        other = method in ("analysis.apply", "analysis.combine")
        assert said.get("units") == (None if other else "K")
        assert said["long_name"] == "Temperature"


@pytest.mark.parametrize(
    "call",
    [
        lambda store: store.analysis.astype("float32", no_data_value=-1.0),
        lambda store: store.bands.change_no_data_value(-1.0, -9999.0),
    ],
    ids=["astype", "change_no_data_value"],
)
def test_a_replaced_no_data_value_is_not_named_any_more(call):
    """`missing_value` would tell a reader to look for the one of before."""
    store = _store()
    store.variables.set(
        "u", store.get_variable("t"), attrs={"missing_value": -9999.0, "units": "K"}
    )
    made = call(store).get_variable("u")
    assert made.no_data_value[0] == -1.0
    assert "missing_value" not in made._variable_attrs
    assert made._variable_attrs["units"] == "K"


@pytest.mark.parametrize("method", AS_THE_STORE)
def test_the_grid_is_changed_as_the_store_does_it(method):
    """`nc.spatial.crop` is `nc.crop` on a store."""
    engine, store = AS_THE_STORE[method]
    made, expected = engine(_store()), store(_store())
    assert made.variable_names == expected.variable_names
    for name in ("t", "u"):
        one, other = made.get_variable(name), expected.get_variable(name)
        assert (one.epsg, one.geotransform) == (other.epsg, other.geotransform)
        np.testing.assert_array_equal(one.read_array(), other.read_array())


def test_the_longitudes_of_every_variable_are_wrapped(tmp_path):
    """It gave the store back as it was, and from a file one without variables."""
    grid = GeoReference(geo=(0.0, 90.0, 0.0, 45.0, 0.0, -45.0), epsg=4326)
    store = NetCDF.from_array(
        np.arange(16.0).reshape(2, 2, 4), geo_ref=grid, variable_name="t"
    )
    store.variables.set("u", store.get_variable("t"))
    store.to_file(tmp_path / "store.nc")
    for one in (store, NetCDF.read_file(tmp_path / "store.nc")):
        made = one.spatial.wrap_longitude()
        for name in ("t", "u"):
            variable = made.get_variable(name)
            assert variable.geotransform[0] == -180.0
            assert variable.read_array()[0, 0].tolist() == [2.0, 3.0, 0.0, 1.0]


def test_the_grid_of_a_store_can_be_asked_for(tmp_path):
    """It is the one of its variables."""
    _store().to_file(tmp_path / "store.nc")
    store = NetCDF.read_file(tmp_path / "store.nc")
    assert store.cell.xy(0, 0) == (0.5, 5.5)
    assert store.cell.rowcol(0.5, 5.5) == (0, 0)


def test_a_deprecated_argument_names_the_line_of_the_caller():
    """Python hides a `DeprecationWarning` that points into a library."""
    store = _store()
    for call in (
        lambda: store.spatial.to_crs(to_epsg=3857),
        lambda: store.analysis.apply(np.sqrt, elementwise=True),
    ):
        with pytest.warns(DeprecationWarning) as seen:
            call()
        assert {one.filename for one in seen} == {__file__}


def test_sieve_cleans_every_step():
    """On a variable the default is its first band, and `band=None` is all of them."""
    classes = np.ones((4, 6, 6))
    classes[:, 2, 2] = 7.0
    store = _store(classes)
    made = store.analysis.sieve(3)
    alone = store.get_variable("t").analysis.sieve(3, band=None)
    assert alone.band_count == 4
    for cells in (made.get_variable("t").read_array(), alone.io.read_array()):
        assert np.asarray(cells)[:, 2, 2].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert store.get_variable("t").analysis.sieve(3).band_count == 1


@pytest.mark.parametrize(
    "call",
    [
        lambda store, band: store.analysis.apply(np.sqrt, band=band),
        lambda store, band: store.analysis.combine(_raster(), np.add, band=band),
        lambda store, band: store.analysis.sieve(3, band=band),
    ],
    ids=["apply", "combine", "sieve"],
)
def test_a_band_is_of_one_variable(call):
    """Two variables may have other steps under one number."""
    store = _store()
    with pytest.raises(ValueError, match=r"get_variable\('t'\)"):
        call(store, 1)


class TestTwoStores:
    """`combine` takes the variable of the same name."""

    def test_each_variable_with_its_own(self):
        """A difference of two runs of a model."""
        store = _store()
        double = store.analysis.apply(lambda cells: cells * 2.0)
        made = double.analysis.combine(store, np.subtract)
        alone = double.get_variable("t").analysis.combine(
            store.get_variable("t"), np.subtract
        )
        for cells in (made.get_variable("t").read_array(), alone.read_array()):
            np.testing.assert_allclose(cells[1:], VALUES[1:])

    def test_a_variable_that_the_other_lacks(self):
        """It is named."""
        other = NetCDF.from_array(VALUES, geo_ref=GRID, variable_name="t")
        engine = _store().analysis
        with pytest.raises(ValueError, match="no variable 'u'"):
            engine.combine(other, np.add)

    def test_a_raster_with_more_bands(self):
        """Its bands have no names, so the steps of the result have no labels."""
        store = NetCDF.from_array(VALUES[0], geo_ref=GRID, variable_name="t")
        made = store.analysis.combine(Dataset.from_array(VALUES, geo_ref=GRID), np.add)
        variable = made.get_variable("t")
        np.testing.assert_allclose(variable.read_array(), VALUES + VALUES[0])
        assert dict(variable._band_dim_values_map) == {"bands": None}

    @pytest.mark.parametrize("few", ["mean", "one step"])
    def test_more_steps_than_the_first_store(self, few, tmp_path):
        """The dates are those of the store that has them, also in the file."""
        cube = _store()
        first = cube.reduce("time", "mean") if few == "mean" else cube.isel(time=[1])
        other = _store(VALUES + 1.0).analysis.fillna(0.0)
        made = first.analysis.combine(other, np.subtract)
        made.to_file(tmp_path / "made.nc")
        for store in (made, NetCDF.read_file(tmp_path / "made.nc")):
            for name in ("t", "u"):
                alone = first.get_variable(name) - other.get_variable(name)
                variable = store.get_variable(name)
                np.testing.assert_allclose(variable.read_array(), alone.read_array())
                assert variable._band_dim_values_map == alone._band_dim_values_map
                assert list(variable._band_dim_values_map["time"]) == [3, 1, 2, 0]
                assert variable._band_dim_time_attrs == alone._band_dim_time_attrs

    def test_dates_that_disagree_are_dropped(self, tmp_path):
        """As for a variable. Numbers in their place would seem to be dates."""
        late = NetCDF.from_array(
            VALUES,
            geo_ref=GRID,
            variable_name="t",
            dims=ExtraDimensions(name="time", values=[7.0, 8.0, 9.0, 10.0]),
        )
        early = NetCDF.from_array(
            VALUES,
            geo_ref=GRID,
            variable_name="t",
            dims=ExtraDimensions(name="time", values=[0.0, 1.0, 2.0, 3.0]),
        )
        made = late - early
        made.to_file(tmp_path / "made.nc")
        for one in (made, NetCDF.read_file(tmp_path / "made.nc")):
            variable = one.get_variable("t")
            assert dict(variable._band_dim_values_map) == {"time": None}
            assert variable.shape == (4, 6, 6)

    def test_dates_that_disagree_beside_a_variable_without_steps(self):
        """`u` has the dates of the other store, and `t` has none, although both say `time`."""
        early, late = _store(), _store()
        early.variables.set("u", early.get_variable("t").isel(time=0, drop=True))
        late = late.assign_coords(time=[7.0, 8.0, 9.0, 10.0])
        made = early - late
        assert dict(made.get_variable("t")._band_dim_values_map) == {"time": None}
        labels = made.get_variable("u")._band_dim_values_map
        assert [list(one) for one in labels.values()] == [[7.0, 8.0, 9.0, 10.0]]

    def test_a_variable_without_steps_beside_a_cube(self):
        """An elevation gets the dates of the cube that is taken from it, and the cube its own."""
        store = _store()
        store.variables.set("u", store.get_variable("t").isel(time=0, drop=True))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*other values")
            made = store.analysis.combine(_store(), np.add)
        for name in ("t", "u"):
            labels = made.get_variable(name)._band_dim_values_map
            assert {one: list(is_at) for one, is_at in labels.items()} == {
                "time": [3.0, 1.0, 2.0, 0.0]
            }


class TestTheOperators:
    """Arithmetic is `combine` with one operand or two."""

    @pytest.mark.parametrize(
        "calculate, expected",
        [
            (lambda one: one * 2.0, VALUES * 2.0),
            (lambda one: 1.0 - one, 1.0 - VALUES),
            (lambda one: -one, -VALUES),
            (lambda one: one + one, VALUES * 2.0),
            (lambda one: one > 25.0, VALUES > 25.0),
        ],
        ids=["times", "from the right", "negative", "two stores", "comparison"],
    )
    def test_every_variable_is_calculated(self, calculate, expected):
        """The gap stays one."""
        made = calculate(_store())
        for name in ("t", "u"):
            cells = made.get_variable(name).read_array(masked=True)
            np.testing.assert_allclose(cells[1:], expected[1:])
            assert np.ma.getmaskarray(cells).sum() == 1


class TestWhatIsNoData:
    """An operation on the values is about the data, and not about where it is."""

    CURVED = DATA / "none__4v__1d1-2d2-3d1__curv.nc"

    @pytest.mark.parametrize(
        "calculate",
        [
            lambda one: one * 2.0,
            lambda one: one - one,
            lambda one: one.analysis.apply(np.square),
            lambda one: one.analysis.round(0),
            lambda one: one.analysis.clip(0.0, 30.0),
            lambda one: one.analysis.fill_domain(1.0),
        ],
        ids=["times", "two stores", "apply", "round", "clip", "fill_domain"],
    )
    def test_the_coordinates_of_a_curved_grid_stay(self, calculate):
        """They are arrays on the map as well, and a crop goes by them."""
        store = NetCDF.read_file(self.CURVED)
        made = calculate(store)
        for name in ("xc", "yc"):
            np.testing.assert_array_equal(
                made.get_variable(name).read_array(),
                store.get_variable(name).read_array(),
            )
        box = {"bbox": (200, 40, 250, 60), "epsg": 4326}
        assert made.crop(**box).get_variable("Tair").shape == (
            store.crop(**box).get_variable("Tair").shape
        )

    def test_a_quality_flag_stays(self):
        """`CMI` names it in `ancillary_variables`."""
        store = NetCDF.read_file(DATA / "cf__9v__1d7-2d2__geos__y-desc.nc")
        made = store - 1.0
        np.testing.assert_array_equal(
            made.get_variable("DQF").read_array(),
            store.get_variable("DQF").read_array(),
        )

    def test_a_variable_off_the_map_is_named(self):
        """The wind of WRF lies between the cells. The rest is calculated."""
        store = NetCDF.read_file(DATA / "none__17v__1d1-2d5-3d6-4d5__stag-str.nc")
        with pytest.warns(UserWarning, match=r"'U', 'V'\] do not lie.*nc\.get"):
            made = store * 2.0
        for name, times in (("T", 2.0), ("U", 1.0)):
            np.testing.assert_allclose(
                made.get_variable(name).read_array(),
                store.get_variable(name).read_array() * times,
            )

    def test_a_store_without_the_map_is_refused(self):
        """All variables of this ROMS file lie on staggered axes."""
        store = NetCDF.read_file(DATA / "cf__8v__1d3-2d3-3d1-4d1__curv-stag.nc")
        with pytest.raises(ValueError, match=r"nc\.get_variable\('salt'\)"):
            _ = store * 2.0


def test_the_axes_keep_their_names_and_the_store_its_title():
    """The grid is the one it was. A store that is changed in place is the same file."""
    store = NetCDF.read_file(DATA / "coards__4v__1d3-3d1__y-desc.nc").copy()
    # What is written anew follows CF, whatever the file did.
    before = {**store.global_attributes, "Conventions": "CF-1.8"}
    made = store - 273.15
    assert store.analysis.apply(np.sqrt, inplace=True) is store
    assert dict(store.global_attributes) == before
    for one in (made, store):
        array = one._raster.GetRootGroup().OpenMDArray("air")
        assert [axis.GetName() for axis in array.GetDimensions()] == [
            "time",
            "lat",
            "lon",
        ]


def test_the_history_of_a_file_stays_with_it(tmp_path):
    """Also when the store is changed in place, and then saved."""
    store = NetCDF.read_file(DATA / "coards__5v__1d4-4d1__y-desc.nc")
    before = store.global_attributes["history"]
    store.analysis.apply(np.abs, inplace=True)
    store.to_file(tmp_path / "store.nc")
    assert (
        before in NetCDF.read_file(tmp_path / "store.nc").global_attributes["history"]
    )


class TestInPlaceAndToAFile:
    """The arguments of a raster method mean the same on a store."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda one: one.analysis.apply(np.negative, inplace=True),
            lambda one: one.analysis.fill_domain(3.0, inplace=True),
            lambda one: one.bands.change_no_data_value(-1.0, -9999.0, inplace=True),
        ],
        ids=["apply", "fill_domain", "change_no_data_value"],
    )
    def test_a_view_of_a_group_in_place(self, call):
        """It keeps its variable and its attributes, and the file is not touched."""
        store = _store()
        store.variables.set("sensor/w", store.get_variable("t"))
        root = store._raster.GetRootGroup()
        text = gdal.ExtendedDataType.CreateString()
        root.OpenGroup("sensor").CreateAttribute("instrument", [], text).Write("A")
        root.CreateAttribute("title", [], text).Write("All")
        view = store.get_group("sensor")
        before = store.get_variable("sensor/w").read_array()
        assert call(view) is view
        assert view.variable_names == ["w"]
        assert view.global_attributes["instrument"] == "A"
        assert "title" not in view.global_attributes
        if view._group_path:
            told = view._raster.GetRootGroup().GetAttributes()
            assert "instrument" not in [one.GetName() for one in told]
        assert not np.array_equal(view.get_variable("w").read_array(), before)
        np.testing.assert_array_equal(
            store.get_variable("sensor/w").read_array(), before
        )

    def test_the_attributes_of_the_groups_stay(self):
        """As the title of the file does."""
        store = _store()
        store.variables.set("sensor/w", store.get_variable("t"))
        text = gdal.ExtendedDataType.CreateString()
        group = store._raster.GetRootGroup().OpenGroup("sensor")
        group.CreateAttribute("instrument", [], text).Write("A")
        store.analysis.apply(np.negative, inplace=True)
        assert store.get_group("sensor").global_attributes["instrument"] == "A"

    @pytest.mark.parametrize(
        "call",
        [
            lambda one, path: one.analysis.fill_domain(3.0, inplace=True, path=path),
            lambda one, path: one.bands.change_no_data_value(
                -1.0, 3.0, inplace=True, path=path
            ),
        ],
        ids=["fill_domain", "change_no_data_value"],
    )
    def test_in_place_and_to_a_file(self, call, tmp_path):
        """The store reads the file then, which has the title of the one before."""
        source = NetCDF.read_file(DATA / "coards__4v__1d3-3d1__y-desc.nc")
        title = source.global_attributes["title"]
        assert call(source, tmp_path / "made.nc") is source
        for one in (source, NetCDF.read_file(tmp_path / "made.nc")):
            assert one.global_attributes["title"] == title
            assert one.variable_names == ["air"]

    @pytest.mark.parametrize(
        "call, first",
        [
            (lambda one, **how: one.analysis.apply(np.negative, **how), -VALUES),
            (
                lambda one, **how: one.analysis.fill_domain(3.0, **how),
                np.full_like(VALUES, 3.0),
            ),
        ],
        ids=["apply", "fill_domain"],
    )
    def test_in_place(self, call, first):
        """The store is changed and returned."""
        store = _store()
        assert call(store, inplace=True) is store
        for name in ("t", "u"):
            cells = store.get_variable(name).read_array()
            np.testing.assert_allclose(cells[1:], first[1:])

    def test_to_a_file(self, tmp_path):
        """What is returned reads it."""
        made = _store().analysis.fill_domain(3.0, path=tmp_path / "filled.nc")
        saved = NetCDF.read_file(tmp_path / "filled.nc")
        for one in (made, saved):
            assert (one.get_variable("u").read_array()[1:] == 3.0).all()


class TestSortby:
    """Every variable is put in the order of its dates."""

    def test_the_dates_go_with_the_steps(self):
        """Also backwards."""
        store = _store()
        for ascending, order in ((True, [3, 1, 2, 0]), (False, [0, 2, 1, 3])):
            made = store.sortby("time", ascending=ascending)
            for name in ("t", "u"):
                variable = made.get_variable(name)
                assert list(variable._band_dim_values_map["time"]) == [
                    [3.0, 1.0, 2.0, 0.0][step] for step in order
                ]
                np.testing.assert_array_equal(
                    variable.read_array(), store.get_variable(name).read_array()[order]
                )

    def test_a_series_along_the_dates_is_left_out(self):
        """It would not fit the new order, and a warning names it."""
        store = _store()
        root = store._raster.GetRootGroup()
        time = root.OpenMDArray("t").GetDimensions()[:1]
        number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        root.CreateMDArray("flag", time, number).Write(np.arange(4.0))
        store._invalidate_caches()
        with pytest.warns(UserWarning, match="flag"):
            made = store.sortby("time")
        assert "flag" not in made._readable_variable_names()

    def test_a_dimension_that_no_variable_has(self):
        """It is named."""
        store = _store()
        with pytest.raises(ValueError, match="'level'"):
            store.sortby("level")

    @pytest.mark.parametrize("dates", [[2.0, 0.0, 1.0], [0.0, 2.0, 1.0]])
    def test_the_dates_of_two_groups(self, dates, tmp_path):
        """One order cannot be right for both when they are not in the same one."""
        dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(
            str(tmp_path / "groups.nc")
        )
        root = dataset.GetRootGroup()
        number = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        plane = []
        for name, labels in (("y", [5.5, 4.5]), ("x", [0.5, 1.5])):
            plane.append(root.CreateDimension(name, None, None, 2))
            root.CreateMDArray(name, plane[-1:], number).Write(np.array(labels))
        for name, labels in (("a", [2.0, 0.0, 1.0]), ("b", dates)):
            group = root.CreateGroup(name)
            time = group.CreateDimension("time", None, None, 3)
            group.CreateMDArray("time", [time], number).Write(np.array(labels))
            cells = np.array(labels)[:, None, None] * np.ones((3, 2, 2))
            group.CreateMDArray("w", [time, *plane], number).Write(cells)
        del dataset, root, group, time, plane
        store = NetCDF.read_file(tmp_path / "groups.nc")
        if dates == [2.0, 0.0, 1.0]:
            made = store.sortby("time")
            for name in ("a/w", "b/w"):
                cells = made.get_variable(name).read_array()
                assert cells[:, 0, 0].tolist() == [0.0, 1.0, 2.0]
        else:
            with pytest.raises(ValueError, match="in different orders"):
                store.sortby("time")


def test_a_table_and_a_file_of_a_store(tmp_path):
    """`nc.io.to_dataframe` is `nc.to_dataframe`, and a GeoTIFF is of one variable."""
    store = _store()
    assert store.io.to_dataframe().equals(store.to_dataframe())
    store.io.to_file(tmp_path / "store.nc")
    assert set(NetCDF.read_file(tmp_path / "store.nc").variable_names) == {
        "t",
        "u",
        "height",
    }
    with pytest.raises(ValueError, match=r"get_variable\('t'\)\.io\.to_file"):
        store.io.to_file(tmp_path / "store.tif")


def test_a_store_that_is_opened_as_a_raster_refuses_too(tmp_path):
    """It has subdatasets and no bands either."""
    _store().to_file(tmp_path / "store.nc")
    store = NetCDF.read_file(tmp_path / "store.nc", open_as_multi_dimensional=False)
    for call in (
        store.terrain.slope,
        lambda: store.analysis.apply(np.sqrt),
        lambda: store.spatial.crop(BASIN),
        lambda: store.sortby("time"),
    ):
        with pytest.raises(ValueError, match=r"nc\.get_variable\('t'\)"):
            call()


def test_a_raster_and_a_variable_are_not_refused():
    """The methods give what they gave."""
    for one in (_raster(), _store().get_variable("t")):
        assert np.asarray(one.terrain.slope()).shape == (6, 6)
        assert len(one.analysis.stats()) == one.band_count
