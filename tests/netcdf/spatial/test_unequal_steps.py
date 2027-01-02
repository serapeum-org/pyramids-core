"""The rows of a grid whose latitudes are not quite equally far apart (#2172).

A Gaussian grid of a climate model is one. Every row was placed with the first step, so the error
added up from row to row: at the far end a crop gave the wrong rows, and a result had the wrong
latitudes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.netcdf import NetCDF

pytestmark = pytest.mark.core

FILE = Path("tests/data/netcdf/cf__12v__1d4-2d5-3d2-4d1__y-asc.nc")
EVERYTHING = {"bbox": (-1.0, -90.0, 360.0, 90.0), "epsg": 4326}


@pytest.fixture(scope="module")
def store() -> NetCDF:
    """128 rows, 1.389 to 1.401 degrees apart, stored from the south."""
    return NetCDF.read_file(FILE)


@pytest.fixture(scope="module")
def latitudes(store) -> np.ndarray:
    """The latitudes of the file, from the north."""
    return np.sort(store.get_dimension_values("lat"))[::-1].astype(float)


def _rows(part, whole) -> list[int]:
    """Which rows of a field those of a part of it are. No two rows of it are equal."""
    part = np.asarray(part).reshape(-1, np.shape(part)[-1])
    return [int(np.flatnonzero((whole == row[0]).any(axis=1))[0]) for row in part]


class TestThePlaceOfTheRows:
    """The step is the mean one, so that the first and the last row are both in place."""

    @pytest.mark.parametrize(
        "read",
        [
            lambda nc: nc,
            lambda nc: nc.get_variable("tas"),
            lambda nc: nc.selection.subset("tas", time=0),
        ],
        ids=["store", "variable", "subset"],
    )
    def test_the_geotransform_ends_at_the_last_row(self, store, latitudes, read):
        """The centre of the first row and the one of the last are those of the file."""
        _, _, _, top, _, step = read(store).geotransform
        assert top + 0.5 * step == pytest.approx(latitudes[0], abs=1e-4)
        assert top + 127.5 * step == pytest.approx(latitudes[-1], abs=1e-4)

    @pytest.mark.parametrize(
        ("south", "inside", "outside"),
        [
            (-33.0, [-30.12], []),
            (-63.0, [-60.93, -62.33], [-63.73]),
            (-78.0, [-76.34, -77.74], [-79.14]),
        ],
    )
    def test_a_box_gives_the_rows_in_it(self, store, latitudes, south, inside, outside):
        """A box of three degrees. The further from the first row, the more rows it missed."""
        tas = store.get_variable("tas")
        whole = tas.read_array().reshape(128, 256)
        part = tas.crop(bbox=(0.0, south, 20.0, south + 3.0), epsg=4326)
        found = latitudes[_rows(part.read_array(), whole)].round(2).tolist()
        assert set(inside) <= set(found)
        assert not set(outside) & set(found)


class TestTheLatitudesOfAResult:
    """An operation that keeps all rows keeps their latitudes."""

    @pytest.mark.parametrize(
        "make",
        [
            lambda nc, path: nc.isel(time=0),
            lambda nc, path: nc.reduce("time", "mean"),
            lambda nc, path: nc.crop(**EVERYTHING),
            lambda nc, path: nc.crop(**EVERYTHING, path=path),
            lambda nc, path: nc.crop(bbox=(10.0, -90.0, 50.0, 90.0), epsg=4326),
        ],
        ids=["isel", "reduce", "crop", "crop to a file", "crop of some columns"],
    )
    def test_all_rows(self, store, latitudes, tmp_path, make):
        """Every latitude is the one of the file."""
        made = make(store, tmp_path / "made.nc")
        name = "y" if "y" in made.dimension_names else "lat"
        np.testing.assert_allclose(
            made.get_dimension_values(name), latitudes, atol=1e-6
        )

    def test_some_rows(self, store, latitudes):
        """They are where the step puts them, as those of the variable cut alone: on one grid with it."""
        box = {"bbox": (-1.0, 20.0, 360.0, 60.0), "epsg": 4326}
        made, alone = store.crop(**box), store.get_variable("tas").crop(**box)
        kept = latitudes[(latitudes > 19.3) & (latitudes < 60.7)]
        found = made.get_dimension_values(f"y_{kept.size}")
        np.testing.assert_allclose(found, kept, atol=0.018)
        assert made.get_variable("tas").spatial.same_grid(alone)

    def test_other_rows_get_their_own(self, store):
        """Cells of another size are not the ones of the file."""
        made = store.resample(2.0)
        steps = np.diff(np.asarray(made.get_dimension_values("y"), dtype=float))
        np.testing.assert_allclose(steps, -2.0)

    def test_a_variable_that_is_added_is_on_these_rows(self, store):
        """It gets no axis of its own, though a raster has only a step to say where its rows are."""
        made = store.crop(**EVERYTHING)
        before = set(made.dimension_names)
        made.variables.set("twice", made.get_variable("tas") * 2)
        made.variables.set("again", store.get_variable("tas").crop(**EVERYTHING))
        assert set(made.dimension_names) == before


def test_equal_steps_keep_their_size():
    """The mean of equal steps is that step."""
    nc = NetCDF.read_file("tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc")
    steps = np.abs(np.diff(np.asarray(nc.get_dimension_values("lat"), dtype=float)))
    assert abs(nc.geotransform[5]) == pytest.approx(steps[0], rel=1e-9)
