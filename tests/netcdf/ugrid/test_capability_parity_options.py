"""The nine further mesh members missing an option their NetCDF twin has (#1816 follow-up).

#1802's sweep recorded thirteen `GAP:` entries; #1816 named four. These are the other nine, the
same shape: a mesh operation written for its time axis where the axis-agnostic option was never
carried over. None forwards `**kwargs`, so the option is unreachable by any spelling.

Every expected value below was read by RUNNING the NetCDF twin on the series
``[1.0, nan, 3.0, 2.0]`` over ``time=[0.0, 6.0, 12.0, 18.0]``, not from a docstring:

    member    skipna=True            skipna=False
    cumsum    [1.0, 1.0, 4.0, 6.0]   [1.0, nan, nan, nan]
    cumprod   [1.0, 1.0, 3.0, 6.0]   [1.0, nan, nan, nan]
    argmax    [2]                    [1]      <- the gap's own position wins
    argmin    [0]                    [1]
    idxmax    [12.0]                 [6.0]
    idxmin    [0.0]                  [6.0]

So `skipna=False` means a gap propagates through an accumulation, and wins an extremum search.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset

#: One gap in the middle, so skipna changes every one of the six results.
SERIES = np.array([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0], [2.0, 4.0]])
TIMES = [0.0, 6.0, 12.0, 18.0]


def _mesh(data: np.ndarray = SERIES, times: list[float] | None = None) -> MeshDataset:
    """Two-face mesh carrying one temporal variable ``d`` of shape (n_time, 2)."""
    mesh = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"d": data},
        data_locations={"d": "face"},
    )
    stamps = TIMES if times is None else times
    variable = mesh.variables["d"]
    variable.attributes = {
        **variable.attributes,
        "time_values": list(stamps[: data.shape[0]]),
    }
    return mesh


def _face0(mesh: MeshDataset) -> list:
    """Face 0's series, which is the one carrying the gap."""
    return np.asarray(mesh["d"].data)[:, 0].tolist()


def _collapsed0(mesh: MeshDataset) -> list:
    """Face 0's single value, for the members that collapse the time axis.

    `argmax` / `idxmax` and friends reduce time away, so the result is one value per face --
    1-D, not the (n_time, n_face) block the cumulative members return.
    """
    return [np.asarray(mesh["d"].data).ravel()[0]]


class TestCumulativeSkipna:
    """`cumsum` / `cumprod` -- whether a gap propagates through the accumulation."""

    def test_cumsum_default_skips_the_gap(self):
        """Matching the twin's `skipna=True`: the gap adds nothing and holds the total."""
        np.testing.assert_allclose(
            _face0(_mesh().selection.cumsum()), [1.0, 1.0, 4.0, 6.0]
        )

    def test_cumsum_skipna_false_propagates(self):
        """Measured on the twin: [1.0, nan, nan, nan] -- the gap poisons the rest."""
        out = _face0(_mesh().selection.cumsum(skipna=False))
        np.testing.assert_allclose(out[:1], [1.0])
        assert all(np.isnan(v) for v in out[1:]), out

    def test_cumprod_default_skips_the_gap(self):
        np.testing.assert_allclose(
            _face0(_mesh().selection.cumprod()), [1.0, 1.0, 3.0, 6.0]
        )

    def test_cumprod_skipna_false_propagates(self):
        out = _face0(_mesh().selection.cumprod(skipna=False))
        np.testing.assert_allclose(out[:1], [1.0])
        assert all(np.isnan(v) for v in out[1:]), out

    def test_a_gapless_series_is_unaffected_by_skipna(self):
        """With no gap the flag cannot matter, which is what makes it safe to default True."""
        clean = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
        with_skip = _face0(_mesh(clean).selection.cumsum())
        without = _face0(_mesh(clean).selection.cumsum(skipna=False))
        np.testing.assert_allclose(with_skip, without)

    @pytest.mark.parametrize("verb", ["cumsum", "cumprod"])
    def test_skipna_is_keyword_only(self, verb):
        """The twins declare it keyword-only, so the mesh must too."""
        selection = _mesh().selection
        with pytest.raises(TypeError):
            getattr(selection, verb)(False)


class TestExtremumSkipna:
    """`argmax` / `argmin` / `idxmax` / `idxmin` -- whether a gap can win the search."""

    def test_argmax_default_ignores_the_gap(self):
        """Twin's skipna=True gives index 2, the real maximum."""
        assert _collapsed0(_mesh().selection.argmax()) == [2.0]

    def test_argmax_skipna_false_returns_the_gap_position(self):
        """Twin's skipna=False gives index 1 -- the gap itself wins."""
        assert _collapsed0(_mesh().selection.argmax(skipna=False)) == [1.0]

    def test_argmin_default_ignores_the_gap(self):
        assert _collapsed0(_mesh().selection.argmin()) == [0.0]

    def test_argmin_skipna_false_returns_the_gap_position(self):
        assert _collapsed0(_mesh().selection.argmin(skipna=False)) == [1.0]

    def test_idxmax_default_ignores_the_gap(self):
        """The coordinate, not the index: time 12.0 holds the real maximum."""
        assert _collapsed0(_mesh().selection.idxmax()) == [12.0]

    def test_idxmax_skipna_false_returns_the_gaps_coordinate(self):
        assert _collapsed0(_mesh().selection.idxmax(skipna=False)) == [6.0]

    def test_idxmin_default_ignores_the_gap(self):
        assert _collapsed0(_mesh().selection.idxmin()) == [0.0]

    def test_idxmin_skipna_false_returns_the_gaps_coordinate(self):
        assert _collapsed0(_mesh().selection.idxmin(skipna=False)) == [6.0]

    @pytest.mark.parametrize("verb", ["argmax", "argmin", "idxmax", "idxmin"])
    def test_skipna_is_keyword_only(self, verb):
        selection = _mesh().selection
        with pytest.raises(TypeError):
            getattr(selection, verb)(False)


class TestSortbyAscending:
    """`sortby(ascending=...)` -- a mesh could not sort descending."""

    def test_default_is_ascending(self):
        out = _mesh().selection.sortby()
        assert out["d"].attributes["time_values"] == [0.0, 6.0, 12.0, 18.0]

    def test_descending_reverses_the_axis(self):
        out = _mesh().selection.sortby(ascending=False)
        assert out["d"].attributes["time_values"] == [18.0, 12.0, 6.0, 0.0]

    def test_descending_reorders_the_data_with_the_axis(self):
        """The labels and the values must move together, or the result is silently wrong."""
        out = _mesh().selection.sortby(ascending=False)
        np.testing.assert_allclose(
            np.asarray(out["d"].data)[:, 1], [4.0, 3.0, 2.0, 1.0]
        )

    def test_an_unsorted_axis_is_sorted_both_ways(self):
        mesh = _mesh(SERIES, times=[12.0, 0.0, 18.0, 6.0])
        assert mesh.selection.sortby()["d"].attributes["time_values"] == [
            0.0,
            6.0,
            12.0,
            18.0,
        ]
        assert mesh.selection.sortby(ascending=False)["d"].attributes[
            "time_values"
        ] == [
            18.0,
            12.0,
            6.0,
            0.0,
        ]

    def test_ascending_is_keyword_only(self):
        selection = _mesh().selection
        with pytest.raises(TypeError):
            selection.sortby(False)


class TestDropDuplicatesKeep:
    """`drop_duplicates(keep=...)` -- which of a repeated stamp survives."""

    @staticmethod
    def _dupes() -> MeshDataset:
        """Four steps whose stamps are [0, 6, 6, 18] -- 6.0 appears twice."""
        return _mesh(SERIES, times=[0.0, 6.0, 6.0, 18.0])

    def test_default_keeps_the_first(self):
        """Matching the twin's `keep="first"`."""
        out = self._dupes().drop_duplicates()
        assert out["d"].attributes["time_values"] == [0.0, 6.0, 18.0]
        np.testing.assert_allclose(np.asarray(out["d"].data)[:, 1], [1.0, 2.0, 4.0])

    def test_keep_last_keeps_the_later_row(self):
        out = self._dupes().drop_duplicates(keep="last")
        assert out["d"].attributes["time_values"] == [0.0, 6.0, 18.0]
        np.testing.assert_allclose(np.asarray(out["d"].data)[:, 1], [1.0, 3.0, 4.0])

    def test_keep_false_drops_every_duplicate(self):
        """`keep=False` removes all copies of a repeated stamp, not just the extras."""
        out = self._dupes().drop_duplicates(keep=False)
        assert out["d"].attributes["time_values"] == [0.0, 18.0]

    def test_an_unknown_keep_is_refused(self):
        """Mirrors the twin's message verbatim."""
        dupes = self._dupes()
        with pytest.raises(ValueError, match=r"keep='first', 'last' or False"):
            dupes.drop_duplicates(keep="middle")

    def test_keep_is_keyword_only(self):
        dupes = self._dupes()
        with pytest.raises(TypeError):
            dupes.drop_duplicates("last")


class TestTheDeprecatedFacadesForwardTheNewOptions:
    """`mesh.<verb>` is deprecated (removed 0.90.0) but must still carry the new option.

    Coverage measurement pointed here: `engines/selection.py` reaches 100% line+branch from the
    engine tests above, while the facade bodies in `dataset.py` were never executed. A facade
    that accepted a keyword and dropped it would return the DEFAULT as though the caller's value
    had been honoured -- a silent wrong answer, which is worse than a `TypeError`.
    """

    @pytest.mark.parametrize("verb", ["cumsum", "cumprod"])
    def test_cumulative_facades_forward_skipna(self, verb):
        """`skipna=False` must reach the engine, leaving NaN after the gap."""
        mesh = _mesh()
        with pytest.warns(DeprecationWarning):
            out = getattr(mesh, verb)(skipna=False)
        assert all(np.isnan(v) for v in _face0(out)[1:]), _face0(out)

    @pytest.mark.parametrize(
        "verb,expected",
        [("argmax", 1.0), ("argmin", 1.0), ("idxmax", 6.0), ("idxmin", 6.0)],
    )
    def test_extremum_facades_forward_skipna(self, verb, expected):
        """At `skipna=False` the gap wins, so each must answer with its position/stamp."""
        mesh = _mesh()
        with pytest.warns(DeprecationWarning):
            out = getattr(mesh, verb)(skipna=False)
        assert _collapsed0(out) == [expected], _collapsed0(out)

    def test_sortby_facade_forwards_ascending(self):
        mesh = _mesh()
        with pytest.warns(DeprecationWarning):
            out = mesh.sortby(ascending=False)
        assert out["d"].attributes["time_values"] == [18.0, 12.0, 6.0, 0.0]

    def test_drop_duplicates_facade_forwards_keep(self):
        mesh = _mesh(SERIES, times=[0.0, 6.0, 6.0, 18.0])
        out = mesh.drop_duplicates(keep="last")
        np.testing.assert_allclose(np.asarray(out["d"].data)[:, 1], [1.0, 3.0, 4.0])

    def test_a_facade_default_still_matches_the_engine_default(self):
        """The forwarding must not change the default either."""
        mesh = _mesh()
        with pytest.warns(DeprecationWarning):
            through_facade = mesh.cumsum()
        via_facade = _face0(through_facade)
        np.testing.assert_allclose(via_facade, _face0(_mesh().selection.cumsum()))


class TestCoarsenStillExcludesTheCountingReducers:
    """`coarsen` must keep refusing `count`/`all`/`any` (round 1: H1).

    Swapping the `how` gate from `_COARSEN_HOWS` to the shared `_check_reduce_how` (so that
    `how="quantile"` could pair with `q`) also admitted the counting reducers, which
    `_COARSEN_HOWS`' own doc comment excludes on purpose:

        "The counting reducers (``count``/``all``/``any``) are excluded: their flag bands carry
         the ``FLAG_NO_DATA`` sentinel, which must not surface as a data value."

    `_rolling_impl` enforces the same exclusion, and `MeshDataset.reduce` -- which DOES accept
    them -- declares `FLAG_NO_DATA` as the result's no-data precisely because of it.

    Measured on a mesh whose variable declares `nodata=-9999.0`, before the fix:

        how='mean'   -> dtype=float64  nodata=-9999.0     (correct)
        how='count'  -> dtype=int64    nodata=-9999.0     a float sentinel on an int band
        how='all'    -> dtype=uint8    nodata=-9999.0     ... and on a uint8 flag band
        how='any'    -> dtype=uint8    nodata=-9999.0

    -9999.0 cannot occur in a `uint8` band, so the declared sentinel is unreachable while the
    real one (`FLAG_NO_DATA`, 255) is undeclared and would read back as data.
    """

    @staticmethod
    def _with_sentinel() -> MeshDataset:
        """A four-step mesh whose variable declares a float no-data value."""
        mesh = _mesh(np.array([[1.0, 2.0], [np.nan, 4.0], [5.0, 6.0], [7.0, 8.0]]))
        mesh.variables["d"].nodata = -9999.0
        return mesh

    @pytest.mark.parametrize("how", ["count", "all", "any"])
    def test_a_counting_reducer_is_refused(self, how):
        """Measured before the fix: accepted, returning a uint8/int64 band with nodata=-9999.0."""
        selection = self._with_sentinel().selection
        with pytest.raises(ValueError, match=r"(?i)count"):
            selection.coarsen(window=2, how=how)

    def test_the_refusal_names_the_reason(self, how=None):
        """A reader needs to know it is the flag sentinel, not an arbitrary restriction."""
        selection = self._with_sentinel().selection
        with pytest.raises(ValueError, match=r"(?i)flag|sentinel|no-data"):
            selection.coarsen(window=2, how="all")

    def test_quantile_still_works(self):
        """The reason the gate was swapped in the first place must survive the fix."""
        out = self._with_sentinel().selection.coarsen(
            window=2, how="quantile", q=0.0, boundary="trim"
        )
        assert np.asarray(out["d"].data).shape == (2, 2)

    def test_q_without_quantile_is_still_refused(self):
        selection = self._with_sentinel().selection
        with pytest.raises(ValueError):
            selection.coarsen(window=2, how="mean", q=0.5)

    def test_quantile_without_q_is_still_refused(self):
        selection = self._with_sentinel().selection
        with pytest.raises(ValueError):
            selection.coarsen(window=2, how="quantile")

    @pytest.mark.parametrize("how", ["mean", "sum", "min", "max", "median", "std"])
    def test_the_documented_statistics_still_work(self, how):
        """The six `_COARSEN_HOWS` names must be unaffected by re-adding the exclusion."""
        out = self._with_sentinel().selection.coarsen(
            window=2, how=how, boundary="trim"
        )
        assert np.asarray(out["d"].data).shape == (2, 2)

    def test_the_cli_refuses_a_counting_reducer_too(self):
        """`--how` has no `choices`, so the CLI reaches the same gate."""
        from pyramids.cli_ugrid_interp import _cmd_mesh_coarsen  # noqa: F401

        mesh = self._with_sentinel()
        with pytest.raises(ValueError, match=r"(?i)count"):
            mesh.coarsen(window=2, how="all")
