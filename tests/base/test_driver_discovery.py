"""Direct contract tests for the shared driver-discovery helpers.

`load_driver` and `fill_registry` carry the load/skip/warn/first-name-wins logic for all three
driver hooks (raster, vector, mesh). The hook suites exercise them indirectly; these pin the shared
contract itself -- that ``construct`` decides class-vs-instance validation, that the ``kind`` label
flows into every warning, that any load failure is a warning and a ``None`` (never an exception),
and that ``fill_registry`` keeps the first of a duplicated name.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import pytest

from pyramids.base._driver_discovery import (
    fill_registry,
    load_driver,
    validate_driver,
)


@dataclass
class FakeEntryPoint:
    """A stand-in entry point: `load_driver` only reads `name`, `value` and `load()`."""

    name: str
    value: str
    obj: Any

    def load(self) -> Any:
        """Return the stored object, or raise it when it is an exception (a failing import)."""
        if isinstance(self.obj, BaseException):
            raise self.obj
        return self.obj


class Good:
    """A minimal driver class that satisfies the raster/vector-style contract."""

    name = "good"
    long_name = "Good"
    api_version = 1
    suffixes = (".good",)
    schemes = ()
    capabilities = frozenset({"read"})

    @classmethod
    def can_open(cls, source: Any) -> bool:
        """Never claim a source; validation only needs this to be callable."""
        return False

    def read(self, source: Any, **kwargs: Any) -> Any:
        """Stub read; validation only needs it to exist and be callable."""
        return None


def _validate(driver: Any) -> str | None:
    """A raster/vector-style validator pinned to the contract `Good` satisfies."""
    return validate_driver(
        driver,
        api_version=1,
        reserved_names=frozenset(),
        reserved_blurb="reader",
        capabilities=frozenset({"read"}),
    )


class TestLoadDriver:
    def test_construct_false_returns_the_class(self):
        ep = FakeEntryPoint("good", "pkg:Good", Good)
        assert (
            load_driver(ep, kind="Raster", validate=_validate, construct=False) is Good
        )

    def test_construct_true_returns_a_constructed_instance(self):
        ep = FakeEntryPoint("good", "pkg:Good", Good)
        loaded = load_driver(ep, kind="Mesh", validate=_validate, construct=True)
        assert isinstance(loaded, Good)

    def test_a_missing_extra_is_skipped_silently(self):
        class NeedsBackend(Good):
            extra = "no_such_backend_xyz"

        ep = FakeEntryPoint("nb", "pkg:NeedsBackend", NeedsBackend)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert (
                load_driver(ep, kind="Raster", validate=_validate, construct=False)
                is None
            )

    def test_a_raising_load_warns_and_returns_none(self):
        ep = FakeEntryPoint("boom", "pkg:boom", ImportError("no module"))
        with pytest.warns(RuntimeWarning, match="could not be loaded"):
            assert (
                load_driver(ep, kind="Raster", validate=_validate, construct=False)
                is None
            )

    def test_a_contract_problem_warns_and_returns_none(self):
        class NoRead(Good):
            capabilities = frozenset()  # drops the required 'read' token

        ep = FakeEntryPoint("nr", "pkg:NoRead", NoRead)
        with pytest.warns(RuntimeWarning, match="it was skipped"):
            assert (
                load_driver(ep, kind="Raster", validate=_validate, construct=False)
                is None
            )

    def test_the_kind_label_flows_into_the_warning(self):
        ep = FakeEntryPoint("boom", "pkg:boom", ImportError("no module"))
        with pytest.warns(RuntimeWarning, match="Vector driver 'boom'"):
            load_driver(ep, kind="Vector", validate=_validate, construct=False)


class TestFillRegistry:
    def test_fills_usable_drivers_keyed_by_name(self):
        resolved: dict[str, Any] = {}
        fill_registry(
            resolved,
            [FakeEntryPoint("good", "pkg:Good", Good)],
            kind="Raster",
            validate=_validate,
            construct=False,
        )
        assert resolved == {"good": Good}

    def test_first_name_wins_and_warns_on_a_collision(self):
        class Other(Good):
            long_name = "Other"

        resolved: dict[str, Any] = {}
        with pytest.warns(RuntimeWarning, match="registered twice"):
            fill_registry(
                resolved,
                [
                    FakeEntryPoint("good", "pkg:Good", Good),
                    FakeEntryPoint("good", "pkg:Other", Other),
                ],
                kind="Raster",
                validate=_validate,
                construct=False,
            )
        assert resolved == {"good": Good}  # the first registration wins

    def test_a_failing_driver_is_skipped_but_others_still_register(self):
        resolved: dict[str, Any] = {}
        with pytest.warns(RuntimeWarning, match="could not be loaded"):
            fill_registry(
                resolved,
                [
                    FakeEntryPoint("boom", "pkg:boom", ImportError("no module")),
                    FakeEntryPoint("good", "pkg:Good", Good),
                ],
                kind="Raster",
                validate=_validate,
                construct=False,
            )
        assert resolved == {"good": Good}
