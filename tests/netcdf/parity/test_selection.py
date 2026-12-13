"""`isel()` selects the band the fixture's own encoding says it should.

`isel` is documented as the positional selection xarray spells the same way, so this suite used
to compute its expectations by calling xarray. #1798 removed that: the expectations now come from
`_frozen`, which states what the fixture holds, and xarray is asked about this data in exactly
one place -- `test_frozen_matches_the_export.py`, which pins the frozen table to the file.

The normalisation is not optional decoration. pyramids reads north-up while
`cf__5v__1d4-4d1__y-asc` stores its rows ascending, so comparing an un-normalised array against
a read fails on all twelve position pairs for a reason that has nothing to do with selection --
`TestIselMatchesXarray.test_the_orientation_normalisation_is_load_bearing` pins that, now against
`_frozen.stored_cube()` rather than a second library.

The `tolerance=` class that used to live here is gone, not converted. Every pyramids-side
assertion in it duplicated `tests/netcdf/selection/test_sel_multi_dim_and_tolerance.py`, which
specifies the same behaviour more tightly -- it asserts the exception *messages* (`tolerance=N`,
`0.5 away`), covers four bounds to this file's three, and compares the selected planes. What was
left after removing the duplication was assertions about *xarray's* own `KeyError`, which is the
pattern #1798 exists to remove. The divergence those tests recorded (xarray raises `KeyError`
for a plain missed label where `sel` raises `ValueError`) is stated in `sel`'s Raises and pinned
in that sibling suite.

Style: Google-style docstrings, <=120 char lines, no inline imports, descriptive assertions.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from tests.netcdf.parity import _frozen
from tests.netcdf.parity._catalogue import open_fixture
from tests.netcdf.parity._harness import ParityView, assert_parity, from_pyramids

pytestmark = pytest.mark.core

FIXTURE = _frozen.FIXTURE
VARIABLE = _frozen.VARIABLE

NT, NL = _frozen.N_TIME, _frozen.N_LEVEL
#: Taken from the frozen table so the axes have one source, not a second copy to drift from.
TIME_VALUES = list(_frozen.TIME_OFFSETS)
LEVEL_VALUES = list(_frozen.LEVELS)
SPATIAL_DIMS = ("lat", "lon")

POSITION_PAIRS = [(t, level) for t in range(NT) for level in range(NL)]
POSITION_IDS = [f"t{t}-l{level}" for t, level in POSITION_PAIRS]


@pytest.fixture(scope="module")
def container():
    """The synthetic 4-D store, opened once for the module."""
    return open_fixture(FIXTURE)


@pytest.fixture(scope="module")
def source(container):
    """The pyramids view of the whole variable, for the no-data mask a subset inherits.

    `isel` and `sel` choose bands; they never change which cells within a band are gaps. So the
    source's mask, sliced the same way as the values, is the mask that describes any of their
    results — which is what `from_pyramids(gaps=...)` needs for a shape-changing operation.
    """
    return from_pyramids(container, VARIABLE)


@pytest.fixture(scope="module")
def exported():
    """The frozen view of the whole variable, on pyramids' raster orientation.

    Named `exported` still, because that is what every test below compares against and what the
    harness calls the non-pyramids side. It no longer comes from `to_xarray()`; it is
    `_frozen.base_view()`, asserted equal to the live export by the fidelity test.
    """
    return _frozen.base_view()


def _expected_side(exported: ParityView, **changes) -> ParityView:
    """Derive one side of a comparison from the whole-variable frozen view.

    The view is immutable, so a subset of it is made with `dataclasses.replace` — the idiom the
    harness documents. `decoded_coords` is dropped because every derived view here narrows or
    removes the time axis, and a full-length instants array alongside a narrowed coordinate
    would describe nothing.

    Args:
        exported: The whole-variable view from `_frozen.base_view`.
        **changes: Fields to replace — `values`, `gaps`, `dims`, `coords`.

    Returns:
        ParityView: The derived expected side.
    """
    return dataclasses.replace(exported, decoded_coords={}, **changes)


class TestIselMatchesXarray:
    """`isel` has to select the band xarray's `isel` selects, for every position."""

    @pytest.mark.parametrize(
        ("time_index", "level_index"), POSITION_PAIRS, ids=POSITION_IDS
    )
    def test_every_position_pair_matches_the_export(
        self, container, source, exported, time_index, level_index
    ):
        """``isel(time=t, pressure_level=l)`` equals the export indexed at ``[t, l]``.

        Args:
            container: The opened store.
            source: The whole-variable pyramids view, for the no-data mask.
            exported: The whole-variable xarray view.
            time_index: Position along ``time``.
            level_index: Position along ``pressure_level``.

        Test scenario:
            All twelve pairs, because a single pair cannot distinguish "selects the right band"
            from "selects a band whose values happen to agree" on a cube this small. Indexing
            the normalised export is xarray's own `isel` composed with the harness' per-cell
            normalisations and its latitude flip, and `isel` over the two leading axes commutes
            with both — so the right-hand side really is `xr_ds.isel(time=t, pressure_level=l)`.
        """
        # #1241: read_array now keeps one axis per band dim; squeeze=True reads the classic
        # 2-D plane so it matches the 2-D (lat, lon) reference assembled below.
        plane = np.asarray(
            container.get_variable(VARIABLE)
            .isel(time=time_index, pressure_level=level_index)
            .read_array(squeeze=True)
        )

        pyramids_side = from_pyramids(
            container,
            VARIABLE,
            values=plane,
            gaps=source.gaps[time_index, level_index],
            dims_override=SPATIAL_DIMS,
        )
        expected_side = _expected_side(
            exported,
            values=exported.values[time_index, level_index],
            gaps=exported.gaps[time_index, level_index],
            dims=SPATIAL_DIMS,
            coords={name: exported.coords[name] for name in SPATIAL_DIMS},
        )

        assert_parity(pyramids_side, expected_side)

    def test_the_orientation_normalisation_is_load_bearing(self, container):
        """The stored plane and the read plane differ, and differ only by the latitude flip.

        Args:
            container: The opened store.

        Test scenario:
            Without this, a reader could reasonably think the harness is ceremony around a
            comparison that would pass anyway. It would not: this store's rows ascend, pyramids
            reads north-up, and the two disagree cell for cell until one is reversed. The stored
            order is `_frozen.stored_cube()` rather than an un-normalised export, so the claim
            rests on what the file holds instead of on a second library (#1798).
        """
        stored_plane = _frozen.stored_cube()[0, 0]
        # #1241: squeeze=True reads the classic 2-D plane so it matches the 2-D stored_plane.
        raw_read = np.asarray(
            container.get_variable(VARIABLE)
            .isel(time=0, pressure_level=0)
            .read_array(squeeze=True)
        )

        assert not np.array_equal(stored_plane, raw_read), (
            "if the two already agreed, the harness would be normalising nothing"
        )
        np.testing.assert_allclose(
            stored_plane[::-1],
            raw_read,
            err_msg="the only difference must be the row order, not the values",
        )

    @pytest.mark.parametrize(
        ("time_index", "level_index"), POSITION_PAIRS, ids=POSITION_IDS
    )
    def test_a_position_names_the_same_coordinate_on_both_sides(
        self, container, time_index, level_index
    ):
        """Position ``i`` carries the same coordinate through both libraries' ``isel``.

        Args:
            container: The opened store.
            time_index: Position along ``time``.
            level_index: Position along ``pressure_level``.

        Test scenario:
            The values agreeing does not by itself prove `isel` *labels* the band it selected
            correctly — a result holding the right numbers under the wrong stamp would pass the
            value comparison. The expected label is the fixture's own axis entry at that
            position, in stored CF offsets, which is what the frozen table records (#1798).
        """
        result = container.get_variable(VARIABLE).isel(
            time=time_index, pressure_level=level_index
        )

        expected_time = _frozen.TIME_OFFSETS[time_index]
        expected_level = _frozen.LEVELS[level_index]

        assert float(result.get_dimension_values("time")[0]) == expected_time, (
            f"time position {time_index}: expected {expected_time}, pyramids says "
            f"{float(result.get_dimension_values('time')[0])}"
        )
        assert (
            float(result.get_dimension_values("pressure_level")[0]) == expected_level
        ), (
            f"level position {level_index}: expected {expected_level}, pyramids says "
            f"{float(result.get_dimension_values('pressure_level')[0])}"
        )

    def test_a_list_selector_matches_the_export(self, container, source, exported):
        """``isel(time=[0, 2])`` keeps both steps, at every level, as the export does.

        Test scenario:
            A multi-position selector keeps a band axis rather than collapsing it, so the
            comparison covers the band ordering as well as the choice of bands — the part a
            single-plane result cannot see.
        """
        kept = [0, 2]
        selected = np.asarray(
            container.get_variable(VARIABLE).isel(time=kept).read_array()
        ).reshape(len(kept), NL, *exported.values.shape[-2:])

        pyramids_side = from_pyramids(
            container,
            VARIABLE,
            values=selected,
            gaps=source.gaps[kept],
            coords_override={"time": [TIME_VALUES[index] for index in kept]},
        )
        expected_side = _expected_side(
            exported,
            values=exported.values[kept],
            gaps=exported.gaps[kept],
            coords={
                **exported.coords,
                "time": np.asarray([TIME_VALUES[index] for index in kept]),
            },
        )

        assert_parity(pyramids_side, expected_side)

    def test_a_slice_selector_matches_the_export(self, container, source, exported):
        """``isel(pressure_level=slice(1, 3))`` keeps the trailing two levels.

        Test scenario:
            The level axis is the *inner* of the two flattened band dims, so narrowing it
            strides through the flat band list rather than taking a contiguous run. That is the
            arithmetic a slice on the outer axis would never exercise, and it is where the band
            order and the declared `_band_dim_sizes` used to disagree — the case that sent six
            of eight planes to the wrong (time, level). Comparing against xarray is what says
            the fix agrees with another implementation and not merely with itself.
        """
        kept = [1, 2]
        selected = np.asarray(
            container.get_variable(VARIABLE)
            .isel(pressure_level=slice(1, 3))
            .read_array()
        ).reshape(NT, len(kept), *exported.values.shape[-2:])

        pyramids_side = from_pyramids(
            container,
            VARIABLE,
            values=selected,
            gaps=source.gaps[:, kept],
            coords_override={"pressure_level": [LEVEL_VALUES[index] for index in kept]},
        )
        expected_side = _expected_side(
            exported,
            values=exported.values[:, kept],
            gaps=exported.gaps[:, kept],
            coords={
                **exported.coords,
                "pressure_level": np.asarray([LEVEL_VALUES[index] for index in kept]),
            },
        )

        assert_parity(pyramids_side, expected_side)
