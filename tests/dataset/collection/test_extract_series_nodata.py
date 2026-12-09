"""`extract_series` must carry nodata, and accept a plain DataFrame (round 1: M3, M4).

M3: the collection's `extract_series` omitted the `nodata=` its single-raster sibling sets, so a
sentinel read from outside the raster survived into `reduce()` as if it were a measurement --
measured as a gauge "mean" of 2147483648.0.

M4: `sample(DataFrame, as_series=True)` crashed, because a plain `DataFrame` has no `.crs` and the
series builder asked for one. `sample` itself has always accepted a `DataFrame` with `x`/`y`.
"""

import numpy as np
import pandas as pd
import pytest

from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection
from pyramids.feature import STATION, FeatureCollection
from pyramids.feature.series import (
    SamplingDataset,
    SamplingVariable,
    SeriesAxis,
)

RASTER = (
    "tests/data/geotiff/"
    "S2A_MSIL2A_20200215T082021_N0214_R121_T36SXA_20200215T110825_image_0_0.tif"
)
STACK = "tests/data/geotiff/rhine"


#: The sentinel the rhine stack declares.
SENTINEL = 2147483648.0


@pytest.fixture(scope="module")
def cube() -> DatasetCollection:
    """The three-raster rainfall stack."""
    return DatasetCollection.from_files(STACK)


@pytest.fixture(scope="module")
def raster() -> Dataset:
    """A 12-band raster."""
    return Dataset.read_file(RASTER)


def _outside(cube: DatasetCollection) -> FeatureCollection:
    """One named point well outside the stack's extent."""
    x0, y0, _, _ = cube.iloc(0).total_bounds
    collection = FeatureCollection.from_xyz(
        [x0 - 5.0], [y0 - 5.0], crs=cube.iloc(0).epsg
    )
    collection["name"] = ["outside"]
    return collection


class TestTheSentinelIsDeclared:
    """M3: a nodata sentinel must be declared, not silently treated as a reading."""

    def test_the_variable_declares_the_rasters_nodata(self, cube):
        """Measured before the fix: `nodata` was None, so nothing marked the value special."""
        series = cube.analysis.extract_series(_outside(cube))
        assert series["value"].nodata is not None, "the sentinel is undeclared"

    def test_the_declared_nodata_is_the_rasters_own(self, cube):
        """A made-up sentinel would be as bad as none -- it has to be the source's."""
        series = cube.analysis.extract_series(_outside(cube))
        expected = cube.iloc(0).no_data_value[0]
        assert series["value"].nodata == expected, (series["value"].nodata, expected)

    def test_the_single_raster_sibling_agrees(self, cube):
        """`sample(as_series=True)` already set this; the two paths must not disagree.

        Read from the rhine stack's first raster, NOT the 12-band S2A fixture this used before.
        Every S2A band reports `no_data_value` of `None`, so the assertion compared `None` to
        `None` and would have passed if the code stopped declaring `nodata` at all. The rhine
        raster declares 2147483648.0, which gives the comparison something to be wrong about.
        """
        raster = cube.iloc(0)
        sentinel = raster.no_data_value[0]
        assert sentinel is not None, (
            "fixture must declare a sentinel or this proves nothing"
        )
        x0, y0, x1, y1 = raster.total_bounds
        points = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=raster.epsg
        )
        points["name"] = ["p"]
        series = raster.analysis.sample(points, as_series=True)
        assert series["value"].nodata == sentinel

    def test_an_inside_point_is_unaffected(self, cube):
        """Declaring nodata must not change a real reading."""
        first = cube.iloc(0)
        x0, y0, x1, y1 = first.total_bounds
        points = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=first.epsg
        )
        points["name"] = ["inside"]
        values = np.asarray(cube.analysis.extract_series(points)["value"].data)
        assert np.isfinite(values).all(), values


class TestADataFrameOfCoordinates:
    """M4: `sample` accepts a plain `DataFrame`; `as_series=True` must too."""

    @staticmethod
    def _frame(raster: Dataset) -> pd.DataFrame:
        """A plain `DataFrame` with `x`/`y` columns and no CRS of any kind."""
        x0, y0, x1, y1 = raster.total_bounds
        return pd.DataFrame(
            {"x": [x0 + (x1 - x0) * 0.37], "y": [y0 + (y1 - y0) * 0.37]}
        )

    def test_it_does_not_crash(self, raster):
        """Measured before the fix: AttributeError about a GeoDataFrame's CRS attribute."""
        series = raster.analysis.sample(self._frame(raster), as_series=True)
        assert series.n_station == 1, series.n_station

    def test_the_values_match_the_array_return(self, raster):
        """The packaging changes; the numbers must not."""
        frame = self._frame(raster)
        expected = np.asarray(raster.analysis.sample(frame))
        series = raster.analysis.sample(frame, as_series=True)
        np.testing.assert_allclose(np.asarray(series["value"].data), expected)

    def test_the_station_gets_a_positional_name(self, raster):
        """A bare coordinate table carries no identity, so one is supplied by row order."""
        series = raster.analysis.sample(self._frame(raster), as_series=True)
        assert series.station_names == ["station_0"], series.station_names

    def test_the_dataset_is_stamped_with_the_rasters_crs(self, raster):
        """A CRS-less input means "already in the raster's CRS", so that stamp is correct.

        I first asserted `epsg is None` here, reasoning that stamping the raster's CRS onto a
        bare coordinate table would be a fabrication. That was wrong, and `sample`'s own
        docstring says so: "Coordinates are in `points_crs` (the raster's own CRS when that is
        `None`)". The raster's CRS IS the documented interpretation of a CRS-less input, so
        recording it is reporting the contract rather than inventing a georeference.
        """
        series = raster.analysis.sample(self._frame(raster), as_series=True)
        assert series.epsg == raster.epsg, (series.epsg, raster.epsg)


class TestTheSentinelIsExcludedFromAReduction:
    """Declaring nodata is not enough -- `reduce` must not average the sentinel.

    The finding was "a sentinel becomes a `reduce` mean". Declaring the value only labels it;
    the reducer still has to leave it out, the way the ragged reducer already leaves an empty
    run out by returning NaN rather than 0.0.
    """

    def test_an_all_nodata_location_reduces_to_nan(self, cube):
        """Measured before the fix: reduce(mean) -> 2147483648.0, a sentinel as a measurement."""
        collection = cube.analysis.extract_series(_outside(cube)).reduce(how=np.mean)
        values = np.asarray(collection["value"], dtype="float64")
        assert np.isnan(values[0]), values[0]

    def test_a_real_location_is_unaffected(self, cube):
        """Masking must not touch a location with real readings."""
        first = cube.iloc(0)
        x0, y0, x1, y1 = first.total_bounds
        points = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=first.epsg
        )
        points["name"] = ["inside"]
        series = cube.analysis.extract_series(points)
        expected = float(np.mean(np.asarray(series["value"].data)))
        got = float(np.asarray(series.reduce(how=np.mean)["value"])[0])
        assert got == pytest.approx(expected), (got, expected)

    @staticmethod
    def _partially_masked(cube: DatasetCollection):
        """A one-gauge series whose first timestep has been set to the sentinel."""
        first = cube.iloc(0)
        x0, y0, x1, y1 = first.total_bounds
        points = FeatureCollection.from_xyz(
            [x0 + (x1 - x0) * 0.37], [y0 + (y1 - y0) * 0.37], crs=first.epsg
        )
        points["name"] = ["mixed"]
        series = cube.analysis.extract_series(points)
        data = np.asarray(series["value"].data).copy()
        data[0, 0] = series["value"].nodata
        series["value"]._data = data
        return series, data[1:, 0]

    def test_a_partial_sentinel_makes_a_plain_mean_unknown(self, cube):
        """`np.mean` over a masked value is NaN, and that is the honest default.

        I first asserted this should be the mean of the surviving values. That is
        `np.nanmean`'s job, not `np.mean`'s -- and the conservative answer is better as the
        default: some of the series was never measured, so its mean is unknown rather than
        quietly computed from a subset the caller did not ask to be chosen.
        """
        series, _ = self._partially_masked(cube)
        got = float(np.asarray(series.reduce(how=np.mean)["value"])[0])
        assert np.isnan(got), got

    def test_nanmean_averages_only_the_real_values(self, cube):
        """The explicit opt-in: ask to ignore the gaps and you get the surviving mean.

        This is what makes the masking useful rather than merely safe -- the sentinel is out of
        the arithmetic either way, and the caller chooses how to treat the hole.
        """
        series, real = self._partially_masked(cube)
        got = float(np.asarray(series.reduce(how=np.nanmean)["value"])[0])
        assert got == pytest.approx(float(np.mean(real))), (got, real.tolist())

    def test_the_sentinel_value_itself_never_survives_a_reduction(self, cube):
        """The finding, stated directly: the fill value must not come back as an answer."""
        series, _ = self._partially_masked(cube)
        sentinel = series["value"].nodata
        for reducer in (np.mean, np.nanmean, np.max, np.nanmax):
            got = float(np.asarray(series.reduce(how=reducer)["value"])[0])
            assert got != sentinel, (reducer.__name__, got)

    def test_clearing_a_declared_sentinel_changes_the_reduction(self):
        """The transition this is named for: a sentinel declared, then cleared.

        Constructed directly rather than through `extract_series`, because the extraction now
        masks each band's sentinel to NaN at READ time (R2-M2) -- so the sentinel never reaches
        the data array and there is no declaration left to clear. Reaching for the extraction
        here is what made the earlier version vacuous: it set `None` to `None` on a fixture with
        no sentinel and asserted nothing.
        """
        gauges = FeatureCollection.from_xyz([0.0, 1.0], [50.0, 51.0], crs=4326)
        gauges["name"] = ["a", "b"]
        data = np.array([[1.0, 2.0], [SENTINEL, 3.0], [3.0, 4.0]])
        variable = SamplingVariable(
            name="value",
            location=STATION,
            shape=(3, 2),
            _data=data,
            nodata=SENTINEL,
        )
        series = SamplingDataset(
            stations=gauges,
            cross_sections=None,
            variables={"value": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=gauges.crs.to_wkt(),
        )
        declared = float(np.asarray(series.reduce(how=np.nanmean)["value"])[0])
        np.testing.assert_allclose(declared, 2.0)
        series["value"].nodata = None
        cleared = float(np.asarray(series.reduce(how=np.nanmean)["value"])[0])
        np.testing.assert_allclose(cleared, float(np.nanmean(data[:, 0])))
        assert cleared != declared, "clearing the sentinel must change the answer"


class TestANonNumericVariableIsLeftAlone:
    """`_without_nodata`'s fallback arm: data that cannot hold `NaN`.

    Masking substitutes `NaN`, which only exists in a float array. A string-valued flag variable
    with a declared sentinel cannot be cast, and there is nothing safe to put in the sentinel's
    place -- so the values are returned untouched rather than mangled or raising.
    """

    @staticmethod
    def _string_variable_dataset():
        """Two gauges, one string-valued flag variable, sentinel ``"bad"``."""
        gauges = FeatureCollection.from_xyz([0.0, 1.0], [50.0, 51.0], crs=4326)
        gauges["name"] = ["g0", "g1"]
        data = np.array([["ok", "bad"], ["ok", "ok"], ["bad", "ok"]], dtype="<U3")
        variable = SamplingVariable(
            name="flag", location="station", shape=(3, 2), nodata="bad", _data=data
        )
        return SamplingDataset(
            stations=gauges,
            cross_sections=None,
            variables={"flag": variable},
            axis=SeriesAxis(values=np.arange(3.0)),
            crs_wkt=gauges.crs.to_wkt(),
        )

    def test_a_string_variable_reduces_without_raising(self):
        """A float cast would raise; the fallback returns the values as they are."""
        dataset = self._string_variable_dataset()
        collection = dataset.reduce(how=lambda values, axis=0: values[0])
        assert list(collection["flag"]) == ["ok", "bad"], list(collection["flag"])

    def test_the_sentinel_is_not_substituted_in_a_string_array(self):
        """There is no NaN to put there, so "bad" survives -- stated, not silently assumed.

        This is the one place the sentinel DOES reach a result, and it is deliberate: the
        alternative is corrupting the array or refusing a legal dataset.
        """
        dataset = self._string_variable_dataset()
        collection = dataset.reduce(how=lambda values, axis=0: values[-1])
        assert "bad" in list(collection["flag"]), list(collection["flag"])
