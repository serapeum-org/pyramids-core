"""The frozen fixture table still describes the file on disk.

`_frozen` replaced xarray as the source of the parity expectations (#1798). That trade is only
safe while the frozen table and the fixture agree: a table that has drifted from the file would
let every parity test in this package pass against an expectation nobody holds any more.

So this module is the seam, and the only place xarray is still asked about
`cf__5v__1d4-4d1__y-asc.nc`. It asserts the frozen base view field-for-field against `to_xr`'s
live output -- values, gaps, dims, coordinates, decoded instants and dtype. Regenerate the
fixture with different numbers and this fails here, loudly and in one place, instead of silently
everywhere else.

It carries `interop` because it imports xarray through the harness; the suites it protects no
longer do.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.netcdf.parity import _frozen
from tests.netcdf.parity._catalogue import open_fixture
from tests.netcdf.parity._harness import to_xr

pytestmark = pytest.mark.interop


@pytest.fixture(scope="module")
def exported():
    """The live xarray view of the fixture variable, normalised by the harness."""
    return to_xr(open_fixture(_frozen.FIXTURE), _frozen.VARIABLE)


@pytest.fixture(scope="module")
def frozen():
    """The frozen view the parity suites compare against."""
    return _frozen.base_view()


class TestTheFrozenTableMatchesTheFile:
    """Every field of the frozen base view equals the live export's."""

    def test_the_values_are_the_positional_encoding(self, exported, frozen):
        """The cube equals `1000*t + 100*p + 10*(4-y) + x`, which is what makes it freezable.

        Args:
            exported: The live xarray view.
            frozen: The frozen view.

        Test scenario:
            Asserted against the export rather than against a second copy of the formula, so a
            fixture rewritten with other values fails instead of agreeing with itself.
        """
        np.testing.assert_array_equal(
            frozen.values,
            exported.values,
            err_msg="the frozen cube no longer matches the exported fixture",
        )

    def test_the_fixture_has_no_gaps(self, exported, frozen):
        """Neither side reports a no-data cell, so the separability argument holds.

        Args:
            exported: The live xarray view.
            frozen: The frozen view.

        Test scenario:
            The per-step tables in the parity suites assume a gap-free cube: a statistic over a
            window is then a statistic over that window's *indices*. A fixture that grew a gap
            would break that silently, so it is pinned here.
        """
        assert not exported.gaps.any(), "the exported fixture grew a no-data cell"
        assert not frozen.gaps.any(), "the frozen cube declares a no-data cell"

    def test_the_dimension_names_and_dtype_agree(self, exported, frozen):
        """`dims` and `dtype` match the export.

        Args:
            exported: The live xarray view.
            frozen: The frozen view.
        """
        assert frozen.dims == exported.dims, (
            f"frozen dims {frozen.dims} != exported {exported.dims}"
        )
        assert frozen.dtype == exported.dtype, (
            f"frozen dtype {frozen.dtype} != exported {exported.dtype}"
        )

    def test_every_coordinate_agrees(self, exported, frozen):
        """Each dimension coordinate matches, latitude's north-up order included.

        Args:
            exported: The live xarray view.
            frozen: The frozen view.

        Test scenario:
            Latitude is the one that would betray a silent orientation change: the file stores
            it ascending and both sides are normalised north-up, so the frozen table spells it
            descending.
        """
        assert sorted(frozen.coords) == sorted(exported.coords), (
            f"frozen coords {sorted(frozen.coords)} != {sorted(exported.coords)}"
        )
        for name, values in exported.coords.items():
            np.testing.assert_array_equal(
                np.asarray(frozen.coords[name]),
                np.asarray(values),
                err_msg=f"frozen coordinate {name!r} no longer matches the export",
            )

    def test_the_decoded_time_instants_agree(self, exported, frozen):
        """The frozen epoch-nanosecond stamps equal the instants xarray decodes.

        Args:
            exported: The live xarray view.
            frozen: The frozen view.

        Test scenario:
            The raw offsets and the decoded instants are two independent readings of the same
            axis, which is what makes comparing them worthwhile; the frozen table has to carry
            both.
        """
        assert sorted(frozen.decoded_coords) == sorted(exported.decoded_coords), (
            "the exported fixture's decoded axes changed"
        )
        for name, values in exported.decoded_coords.items():
            np.testing.assert_array_equal(
                np.asarray(frozen.decoded_coords[name]).astype("int64"),
                np.asarray(values).astype("int64"),
                err_msg=f"frozen instants for {name!r} no longer match the export",
            )
