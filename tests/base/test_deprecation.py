"""Tests for `pyramids.base._deprecation`."""

from __future__ import annotations

import inspect

import pytest

from pyramids.base._deprecation import renamed_arguments

pytestmark = pytest.mark.core


class _Scale:
    @renamed_arguments("1.0.0", by="factor", plus="offset")
    def apply(self, factor, offset=0):
        """Scale."""
        return 2 * factor + offset


class TestRenamedArguments:
    def test_the_old_name_works_and_warns(self):
        scale = _Scale()
        with pytest.warns(DeprecationWarning, match=r"apply\(by=.*1\.0\.0.*`factor=`"):
            scaled = scale.apply(by=3)
        assert scaled == 6

    def test_several_old_names_at_once(self):
        scale = _Scale()
        with pytest.warns(DeprecationWarning) as caught:
            scaled = scale.apply(by=3, plus=1)
        assert scaled == 7
        assert len(caught) == 2

    def test_the_warning_points_at_the_caller(self):
        scale = _Scale()
        with pytest.warns(DeprecationWarning) as caught:
            scale.apply(by=3)
        assert caught[0].filename == __file__

    def test_the_new_name_and_a_positional_call_do_not_warn(self, recwarn):
        assert _Scale().apply(3) == _Scale().apply(factor=3) == 6
        assert not recwarn.list

    def test_both_names_are_refused(self):
        scale = _Scale()
        with pytest.raises(TypeError, match="both `factor` and its old name `by`"):
            scale.apply(by=1, factor=2)

    def test_the_signature_shows_only_the_new_names(self):
        assert list(inspect.signature(_Scale.apply).parameters) == [
            "self",
            "factor",
            "offset",
        ]
