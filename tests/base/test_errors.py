"""Tests for pyramids.base._errors custom exception classes.

Ensures every exception class inherits from _PyramidsError, str(e) returns
the message, construction logs at DEBUG (not ERROR), and caught exceptions
are still traceable via DEBUG logs.
"""

import ast
import logging
import warnings
from pathlib import Path

import pytest

import pyramids
from pyramids import errors as public_errors
from pyramids.base._errors import (
    AlignmentError,
    DatasetNotFoundError,
    DriverNotExistError,
    FailedToSaveError,
    FileFormatNotSupportedError,
    NoDataValueError,
    OptionalPackageDoesNotExist,
    OutOfBoundsError,
    OverviewTargetError,
    ReadOnlyError,
    _PyramidsError,
)

pytestmark = pytest.mark.core

ALL_ERRORS = [
    ReadOnlyError,
    DatasetNotFoundError,
    NoDataValueError,
    AlignmentError,
    DriverNotExistError,
    FileFormatNotSupportedError,
    OptionalPackageDoesNotExist,
    FailedToSaveError,
    OutOfBoundsError,
    OverviewTargetError,
]


class TestPyramidsErrorBase:
    """Tests for the _PyramidsError base class."""

    def test_str_returns_message(self):
        """str(_PyramidsError) should return the error message.

        Test scenario:
            The base class calls super().__init__(message), so str()
            must return the message, not an empty string.
        """
        exc = _PyramidsError("base error")
        assert str(exc) == "base error", f"Expected 'base error', got '{str(exc)}'"

    def test_args_contains_message(self):
        """_PyramidsError.args should contain the message.

        Test scenario:
            Standard args tuple should have the message as first element.
        """
        exc = _PyramidsError("args test")
        assert exc.args == ("args test",), f"Expected ('args test',), got {exc.args}"

    def test_logs_debug_with_class_name(self, caplog):
        """_PyramidsError should log at DEBUG with the class name prefix.

        Test scenario:
            The log message should include '_PyramidsError: <message>' for
            traceability.
        """
        with caplog.at_level(logging.DEBUG):
            _ = _PyramidsError("base debug test")
        assert "_PyramidsError: base debug test" in caplog.text, (
            f"Expected '_PyramidsError: base debug test' in log, got: {caplog.text}"
        )

    def test_inherits_from_exception(self):
        """_PyramidsError should inherit from Exception.

        Test scenario:
            The base class itself must be a subclass of Exception.
        """
        assert issubclass(_PyramidsError, Exception), (
            "_PyramidsError should inherit from Exception"
        )


class TestExceptionHierarchy:
    """Tests for the concrete exception classes listed in `ALL_ERRORS`."""

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_str_returns_message(self, exc_class):
        """str(exception) should return the error message.

        Test scenario:
            Construct the exception with a message and verify str()
            returns it (not an empty string).
        """
        msg = f"test message for {exc_class.__name__}"
        exc = exc_class(msg)
        assert str(exc) == msg, (
            f"str({exc_class.__name__}) should return the message, got '{str(exc)}'"
        )

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_inherits_from_pyramids_error(self, exc_class):
        """All custom exceptions should inherit from _PyramidsError.

        Test scenario:
            Every concrete exception must be a subclass of the base class,
            enabling catch-all with `except _PyramidsError`.
        """
        assert issubclass(exc_class, _PyramidsError), (
            f"{exc_class.__name__} should inherit from _PyramidsError"
        )

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_inherits_from_exception(self, exc_class):
        """All custom exceptions should inherit from Exception.

        Test scenario:
            Verify the class is a subclass of Exception so it can be
            caught with `except Exception`.
        """
        assert issubclass(exc_class, Exception), (
            f"{exc_class.__name__} should inherit from Exception"
        )

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_raise_and_catch(self, exc_class):
        """Each exception should be raisable and catchable by its type.

        Test scenario:
            Raise the exception and catch it by its specific type,
            verifying the message is preserved through the raise/catch cycle.
        """
        msg = f"catch test for {exc_class.__name__}"
        with pytest.raises(exc_class, match="catch test"):
            raise exc_class(msg)

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_catchable_as_pyramids_error(self, exc_class):
        """Each exception should be catchable via `except _PyramidsError`.

        Test scenario:
            Raise a concrete exception and catch it using the base class.
            This verifies the inheritance chain works for catch-all handlers.
        """
        msg = f"base catch for {exc_class.__name__}"
        with pytest.raises(_PyramidsError, match="base catch"):
            raise exc_class(msg)

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_logs_debug_on_construction(self, exc_class, caplog):
        """Exception construction should log at DEBUG level (not ERROR).

        Test scenario:
            Create an exception and verify a DEBUG record is emitted
            (for traceability) but no ERROR record (to avoid log pollution).
        """
        with caplog.at_level(logging.DEBUG):
            exc_class("trace this message")
        debug_records = [r for r in caplog.records if r.levelno == logging.DEBUG]
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(debug_records) >= 1, (
            f"{exc_class.__name__} should log at DEBUG on construction"
        )
        assert "trace this message" in caplog.text, (
            "DEBUG log should contain the exception message"
        )
        assert len(error_records) == 0, (
            f"{exc_class.__name__} should NOT log at ERROR on construction, "
            f"but found {len(error_records)} ERROR records"
        )

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_debug_log_includes_class_name(self, exc_class, caplog):
        """DEBUG log message should include the exception class name.

        Test scenario:
            The log format is '{ClassName}: {message}' for easy grep/filtering.
        """
        with caplog.at_level(logging.DEBUG):
            exc_class("class name test")
        expected = f"{exc_class.__name__}: class name test"
        assert expected in caplog.text, (
            f"Expected '{expected}' in log, got: {caplog.text}"
        )

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_caught_exception_still_logs_debug(self, exc_class, caplog):
        """Caught-and-handled exceptions should still produce a DEBUG log.

        Test scenario:
            Raise and catch the exception inside a try/except. The DEBUG
            log should still appear because it's emitted at construction
            time, before the exception is raised or caught.
        """
        with caplog.at_level(logging.DEBUG):
            try:
                raise exc_class("caught but logged")
            except exc_class:
                pass
        assert "caught but logged" in caplog.text, (
            f"Caught {exc_class.__name__} should still produce DEBUG log"
        )

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_args_tuple_contains_message(self, exc_class):
        """Exception.args should contain the message.

        Test scenario:
            The standard `args` tuple should have the message as its
            first element, enabling framework-level error reporting.
        """
        msg = f"args test for {exc_class.__name__}"
        exc = exc_class(msg)
        assert exc.args == (msg,), f"Expected args=({msg!r},), got {exc.args}"


class TestErrorsReExport:
    """Tests for the public :mod:`pyramids.errors` re-export surface.

    The module is a thin re-export of the private ``pyramids.base._errors``;
    these tests guard the surface contract (every name in ``__all__`` is
    importable, resolves to a class, and participates in the
    ``PyramidsError`` hierarchy).
    """

    def test_module_importable(self):
        """:mod:`pyramids.errors` imports cleanly.

        Test scenario:
            A downstream user who follows the import advice in the module
            docstring (``from pyramids import errors``) must not see
            a deferred :class:`ImportError`.
        """
        import pyramids.errors  # noqa: F401

    def test_pyramids_error_exposed_as_public_name(self):
        """:class:`PyramidsError` is the public alias of the private base.

        Test scenario:
            The module docstring promises ``except errors.PyramidsError``
            works, so the public name must resolve to the underlying
            :class:`_PyramidsError` base class.
        """
        assert public_errors.PyramidsError is _PyramidsError, (
            "pyramids.errors.PyramidsError must alias the private base"
        )

    def test_all_entries_are_importable_attributes(self):
        """Every name in ``__all__`` resolves to a module attribute.

        Test scenario:
            A star-import (or static analyser) must not see dangling
            names. Every listed name must be an attribute on the module.
        """
        missing = [
            name for name in public_errors.__all__ if not hasattr(public_errors, name)
        ]
        assert not missing, f"Names in __all__ with no attribute: {missing}"

    @pytest.mark.parametrize("exc_class", ALL_ERRORS, ids=lambda c: c.__name__)
    def test_each_concrete_class_reexported(self, exc_class):
        """Every private concrete exception is also re-exported publicly.

        Args:
            exc_class: One of the concrete exception classes that lives
                in :mod:`pyramids.base._errors`.

        Test scenario:
            Iterate the full exception hierarchy and assert each one is
            accessible via :mod:`pyramids.errors` by its unqualified
            class name. This is the promise of the public re-export.
        """
        assert getattr(public_errors, exc_class.__name__, None) is exc_class, (
            f"{exc_class.__name__} must be re-exported from pyramids.errors"
        )

    def test_overview_target_error_is_re_exported_by_identity(self):
        """``OverviewTargetError`` is in ``__all__`` and is the private class itself.

        Test scenario:
            The overview guard raises it and the module docstring tells callers to
            import exceptions from here — expected: the name is in ``__all__``, so a
            star-import and the static analysers see it, and it resolves to the very
            class the engine raises, not a same-named copy an ``except`` would miss.
        """
        assert "OverviewTargetError" in public_errors.__all__, (
            f"OverviewTargetError must be listed in __all__, got {public_errors.__all__}"
        )
        assert public_errors.OverviewTargetError is OverviewTargetError, (
            "the public name must be the class the engine raises, not a copy"
        )


# Directory name the wheel vendors third-party packages under; never pyramids' own code.
_VENDORED_DIR = "_vendor"


class TestFacadeCompleteness:
    """`pyramids.errors` is the single public home, so nothing may be unreachable.

    `errors.py` promises that `except PyramidsError` catches every pyramids
    failure and that a warning category can be filtered through this module.
    Both promises were broken: ten `*Error` / `*Warning` classes were not
    re-exported, and `NoMeshTopologyError` inherited only `ValueError`, so it
    escaped the hierarchy entirely (#1960).
    """

    @staticmethod
    def _declared_error_classes(
        package_root: Path | None = None,
    ) -> dict[str, list[str]]:
        """Every public `*Error` / `*Warning` class pyramids itself defines.

        Parsed with `ast` rather than imported, so the scan does not depend on
        optional extras being installed.

        Vendored third-party code is skipped. The built wheel vendors `osgeo_utils`
        under `pyramids/_vendor/`, and its `gdal2tiles.py` declares `GDALError` and
        `Gdal2TilesError` -- GDAL's own classes, which `pyramids.errors` must not
        claim and `except PyramidsError` was never meant to catch. A source checkout
        has no `_vendor/`, so including it was invisible everywhere except the
        wheel-verify jobs, where it failed the release gate.

        Args:
            package_root: The package directory to scan. Defaults to the installed
                `pyramids` package; a test passes its own tree to exercise the
                vendored-code exclusion without needing a built wheel.

        Returns:
            dict[str, list[str]]: Class name mapped to the modules declaring it.
        """
        if package_root is None:
            package_root = Path(pyramids.__file__).parent
        declared: dict[str, list[str]] = {}
        for module in package_root.rglob("*.py"):
            if _VENDORED_DIR in module.relative_to(package_root).parts:
                continue
            tree = ast.parse(module.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                is_error_class = isinstance(node, ast.ClassDef) and (
                    node.name.endswith("Error") or node.name.endswith("Warning")
                )
                if is_error_class and not node.name.startswith("_"):
                    declared.setdefault(node.name, []).append(
                        str(module.relative_to(package_root))
                    )
        return declared

    def test_every_error_and_warning_is_reachable_from_the_facade(self):
        """No public error or warning class may be missing from `pyramids.errors`.

        Test scenario:
            The guard the issue asked for: walk every class under the package
            whose name ends in `Error` or `Warning` and assert it is an
            attribute of the public facade. This is what caught three classes
            the audit itself missed.
        """
        declared = self._declared_error_classes()
        unreachable = {
            name: modules
            for name, modules in declared.items()
            if not hasattr(public_errors, name)
        }
        assert not unreachable, (
            "these classes are not reachable from pyramids.errors: "
            + ", ".join(f"{n} ({'; '.join(m)})" for n, m in sorted(unreachable.items()))
        )

    def test_vendored_third_party_errors_are_not_required_in_the_facade(self, tmp_path):
        """A vendored package's own `*Error` classes must not be demanded of the facade.

        Args:
            tmp_path: pytest temporary directory, used as a synthetic package root.

        Test scenario:
            Built against a synthetic tree rather than the real package, because a source
            checkout has no `_vendor/` -- that absence is precisely why shipping the
            unfiltered scan broke only the wheel-verify jobs and passed every dev run.
            `pyramids/_vendor/osgeo_utils/gdal2tiles.py` is the real case: it declares
            `GDALError` and `Gdal2TilesError`, which belong to GDAL.
        """
        (tmp_path / "_vendor" / "osgeo_utils").mkdir(parents=True)
        (tmp_path / "_vendor" / "osgeo_utils" / "gdal2tiles.py").write_text(
            "class GDALError(Exception):\n    pass\n\n\n"
            "class Gdal2TilesError(GDALError):\n    pass\n",
            encoding="utf-8",
        )
        (tmp_path / "own.py").write_text(
            "class OwnPyramidsError(Exception):\n    pass\n", encoding="utf-8"
        )

        declared = self._declared_error_classes(tmp_path)

        assert "OwnPyramidsError" in declared, (
            f"the scan must still find pyramids' own error classes, got {sorted(declared)}"
        )
        vendored = {"GDALError", "Gdal2TilesError"} & set(declared)
        assert not vendored, (
            f"vendored third-party error classes leaked into the facade requirement: "
            f"{sorted(vendored)}. They are GDAL's, not pyramids', and demanding them in "
            f"pyramids.errors fails every wheel-verify job while passing in a source tree."
        )

    def test_mesh_topology_error_is_catchable_as_a_pyramids_error(self):
        """`NoMeshTopologyError` must be caught by `except PyramidsError`.

        Test scenario:
            It inherited only `ValueError`, so the documented catch-all missed
            it. It must now satisfy both, keeping `except ValueError` working.
        """
        assert issubclass(
            public_errors.NoMeshTopologyError, public_errors.PyramidsError
        ), "NoMeshTopologyError escapes the PyramidsError hierarchy"
        assert issubclass(public_errors.NoMeshTopologyError, ValueError), (
            "NoMeshTopologyError must stay a ValueError for existing handlers"
        )

    @pytest.mark.parametrize(
        "name",
        [
            "AssetMetadataWarning",
            "AssetVerificationWarning",
            "NoDataSentinelWarning",
        ],
    )
    def test_documented_filterwarnings_recipe_works(self, name):
        """The recipe `errors.py` prescribes must not raise `AttributeError`.

        Args:
            name: A pyramids warning category that was unreachable.

        Test scenario:
            `warnings.filterwarnings("ignore", category=errors.<W>)` is the
            module's own documented recipe; it raised `AttributeError` for
            every warning category defined outside `base/_errors.py`.
        """
        category = getattr(public_errors, name)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=category)
        assert issubclass(category, Warning), f"{name} is not a warning category"

    @pytest.mark.parametrize(
        "name",
        [
            "AssetMetadataWarning",
            "AssetVerificationWarning",
            "GeolocationArrayError",
            "NoDataSentinelWarning",
            "NoMeshTopologyError",
            "StacAssetError",
            "StacError",
            "UnsupportedAssetError",
            "UnsupportedMeshFormatError",
            "VectorTileServerError",
        ],
    )
    def test_previously_unreachable_class_is_exported(self, name):
        """Each class the facade omitted is now re-exported and listed.

        Args:
            name: A class that `pyramids.errors` did not expose.

        Test scenario:
            Presence on the module is not enough -- it must also be in
            `__all__`, which is what `from pyramids.errors import *` and the
            docs build read.
        """
        assert hasattr(public_errors, name), f"pyramids.errors is missing {name}"
        assert name in public_errors.__all__, f"{name} is absent from __all__"
