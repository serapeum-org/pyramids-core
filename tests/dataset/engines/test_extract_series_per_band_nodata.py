"""Every band's own sentinel is excluded, not just band 0's (round 2: R2-M2).

A `SamplingVariable` carries ONE scalar `nodata`, but a `Dataset` may declare a different
sentinel per band -- `tests/dataset/engines/test_bands_select.py` sets
`no_data_value = [-1.0, -2.0, -3.0, -4.0]`, so that is a supported, tested state. Every band was
stacked under band 0's sentinel alone, so the others' fill values survived a reduction:
`np.nanmax` returned `-2.0`, one of the raster's own fill values, and `np.nanmean` returned
`-2.5`, the average of two of them.

Round 1's sentinel test iterates the same four reducers but only over the 1-band rhine stack, and
the 12-band S2A fixture hides the defect because all of its bands report `None`.
"""

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection

SENTINELS = (-1.0, -2.0, -3.0)


@pytest.fixture()
def banded_raster() -> Dataset:
    """A 3-band raster whose bands each declare a DIFFERENT fill value."""
    array = np.arange(3 * 4 * 4, dtype="float32").reshape(3, 4, 4)
    dataset = Dataset.from_array(
        array,
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
    )
    dataset.no_data_value = list(SENTINELS)
    return dataset


@pytest.fixture()
def outside_point() -> FeatureCollection:
    """A named point well outside the raster, so every band reads its fill value."""
    collection = FeatureCollection.from_xyz([100.0], [100.0], crs=4326)
    collection["name"] = ["outside"]
    return collection


class TestNoBandsSentinelSurvivesAReduction:
    """The invariant round 1 set, now on a per-band stack."""

    @pytest.mark.parametrize("reducer", [np.mean, np.nanmean, np.max, np.nanmax])
    def test_the_reduction_is_not_a_fill_value(
        self, banded_raster, outside_point, reducer
    ):
        """Measured before the fix: nanmax -> -2.0, nanmean -> -2.5."""
        series = banded_raster.analysis.extract_series(outside_point)
        value = float(np.asarray(series.reduce(how=reducer)["value"])[0])
        assert value not in SENTINELS, (
            f"{reducer.__name__} returned the fill value {value}"
        )

    @pytest.mark.parametrize("reducer", [np.mean, np.nanmean, np.max, np.nanmax])
    def test_an_all_fill_location_reduces_to_nan(
        self, banded_raster, outside_point, reducer
    ):
        """A location that read nothing real has no measurement to report."""
        series = banded_raster.analysis.extract_series(outside_point)
        assert np.isnan(float(np.asarray(series.reduce(how=reducer)["value"])[0]))

    def test_the_data_column_is_blanked_per_band(self, banded_raster, outside_point):
        """The masking happens at read time, where each band's sentinel is still known."""
        series = banded_raster.analysis.extract_series(outside_point)
        values = np.asarray(series.variables["value"].data).ravel()
        assert np.isnan(values).all(), values.tolist()


class TestTheDeclaredSentinelIsHonest:
    """What a single scalar field can and cannot claim about a stack."""

    def test_differing_sentinels_declare_none(self, banded_raster, outside_point):
        """After masking there is no single number the stack is filled with."""
        series = banded_raster.analysis.extract_series(outside_point)
        assert series.variables["value"].nodata is None

    def test_uniform_sentinels_are_still_declared(self, banded_raster, outside_point):
        """A uniform (and so a single-band) stack keeps reporting its value, as before."""
        banded_raster.no_data_value = [-9.0, -9.0, -9.0]
        series = banded_raster.analysis.extract_series(outside_point)
        assert series.variables["value"].nodata == -9.0

    def test_a_real_reading_is_untouched(self, banded_raster):
        """Masking must not disturb a point that reads real values in every band."""
        points = FeatureCollection.from_xyz([0.5], [3.5], crs=4326)
        points["name"] = ["inside"]
        series = banded_raster.analysis.extract_series(points)
        values = np.asarray(series.variables["value"].data).ravel()
        assert np.isfinite(values).all(), values.tolist()
        np.testing.assert_allclose(values, [0.0, 16.0, 32.0])
