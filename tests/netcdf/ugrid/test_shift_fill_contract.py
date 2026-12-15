"""`shift(fill_value=)`'s validation and its effect on the active mask (round 1: M2, M3).

Two findings from review round 1, both about the option added in `efb2296ec`:

- **M2** -- the mesh never validated `fill_value`, where `NetCDFBase.shift` refuses a bool by
  name through `_check_fill_value`. `True` is a `Real` equal to 1, so it silently filled `1.0`.
  The mesh now calls the twin's own checker, imported rather than copied.
- **M3** -- the per-step `active` mask marked every vacated step inactive, under a comment whose
  premise ("a shifted-in step holds NaN data") the new option invalidates. A step holding a
  number the caller chose is not missing data.
"""

import numpy as np
import pytest

from pyramids.netcdf.ugrid import MeshDataset


def _mesh(active: bool = False) -> MeshDataset:
    """Three steps over two faces, optionally carrying an all-active per-step mask."""
    mesh = MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"d": np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])},
        data_locations={"d": "face"},
    )
    if active:
        mesh.variables["d"].active = np.ones((3, 2), dtype=bool)
    return mesh


class TestFillValueIsValidated:
    """M2 -- a bool must be refused, as the twin refuses it."""

    @pytest.mark.parametrize("bad", [True, False, np.bool_(True)])
    def test_a_boolean_is_refused(self, bad):
        """Measured before the fix: `fill_value=True` silently filled 1.0."""
        selection = _mesh().selection
        with pytest.raises(TypeError, match=r"real fill_value or None"):
            selection.shift(1, fill_value=bad)

    @pytest.mark.parametrize("bad", ["x", [1.0], object()])
    def test_a_non_number_is_refused(self, bad):
        selection = _mesh().selection
        with pytest.raises(TypeError, match=r"real fill_value or None"):
            selection.shift(1, fill_value=bad)

    @pytest.mark.parametrize("good", [0.0, -99.0, 7, np.float64(1.5)])
    def test_a_real_number_is_accepted(self, good):
        out = np.asarray(_mesh().selection.shift(1, fill_value=good)["d"].data)
        np.testing.assert_allclose(out[0], [float(good), float(good)])

    def test_none_is_accepted_and_fills_nan(self):
        out = np.asarray(_mesh().selection.shift(1, fill_value=None)["d"].data)
        assert np.isnan(out[0]).all(), out[0]


class TestTheActiveMaskFollowsTheFill:
    """M3 -- inactive only when the vacated step really holds nothing."""

    def test_a_nan_fill_marks_the_step_inactive(self):
        """The original behaviour, which was right for the NaN case."""
        out = _mesh(active=True).selection.shift(1)["d"]
        assert out.active is not None
        assert not np.asarray(out.active)[0].any(), np.asarray(out.active)[0]

    def test_a_real_fill_marks_the_step_active(self):
        """Measured before the fix: inactive, hiding the value the caller asked for."""
        out = _mesh(active=True).selection.shift(1, fill_value=-99.0)["d"]
        assert out.active is not None
        assert np.asarray(out.active)[0].all(), np.asarray(out.active)[0]

    def test_the_surviving_steps_keep_their_mask(self):
        """Only the vacated row's mask changes."""
        out = _mesh(active=True).selection.shift(1, fill_value=-99.0)["d"]
        assert np.asarray(out.active)[1:].all()

    def test_a_negative_shift_marks_the_tail(self):
        """The vacated end moves with the direction of the shift."""
        out = _mesh(active=True).selection.shift(-1, fill_value=-99.0)["d"]
        assert np.asarray(out.active)[-1].all()
        nan_out = _mesh(active=True).selection.shift(-1)["d"]
        assert not np.asarray(nan_out.active)[-1].any()
