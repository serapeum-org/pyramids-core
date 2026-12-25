"""Public pyramids exception hierarchy.

Every exception raised by pyramids inherits from :class:`PyramidsError`,
so a caller that wants to catch any pyramids failure can write::

    from pyramids import errors

    try:
        ds = Dataset.read_file(path)
    except errors.PyramidsError:
        ...

Finer-grained handlers stay useful: most concrete classes also inherit
from a matching Python builtin (`ValueError` / `RuntimeError`) so
existing `except ValueError:` / `except RuntimeError:` blocks keep
working without change.

Every pyramids-emitted warning category is re-exported here too, so a
caller who wants to filter one writes
`warnings.filterwarnings("ignore", category=errors.ContainerRasterWarning)`
against this public module. Warning categories subclass `UserWarning`
rather than `PyramidsError` -- they are filtered by category, not caught.

This module is the *complete* public surface: every `*Error` and
`*Warning` class the package defines is reachable from here, which
`tests/base/test_errors.py::TestFacadeCompleteness` enforces so a class
added in a feature module cannot silently go missing again (#1960).

The implementation lives in :mod:`pyramids.base._errors`; that module
is private and its signatures may change without notice. Always import
exception classes from here instead.
"""

from __future__ import annotations

from pyramids.base._errors import (
    AlignmentError,
    AssetMetadataWarning,
    AssetVerificationWarning,
    ContainerRasterWarning,
    CoverageError,
    CRSError,
    DatasetNotFoundError,
    DriverNotExistError,
    DtypeNarrowingWarning,
    FailedToSaveError,
    FeatureError,
    FileFormatNotSupportedError,
    GeolocationArrayError,
    GeometryWarning,
    InvalidGeometryError,
    NoDataCollisionWarning,
    NoDataSentinelWarning,
    NoDataValueError,
    NoMeshTopologyError,
    OGCAPIError,
    OptionalPackageDoesNotExist,
    OutOfBoundsError,
    OverviewTargetError,
    ReadOnlyError,
    StacAssetError,
    StacError,
    TimeDecodingWarning,
    UnsupportedAssetError,
    UnsupportedMeshFormatError,
    VectorDriverError,
    VectorTileServerError,
    WCSError,
    WFSError,
    WMSError,
)
from pyramids.base._errors import _PyramidsError as PyramidsError

__all__ = [
    "PyramidsError",
    "AlignmentError",
    "AssetMetadataWarning",
    "AssetVerificationWarning",
    "ContainerRasterWarning",
    "CoverageError",
    "CRSError",
    "DatasetNotFoundError",
    "DriverNotExistError",
    "DtypeNarrowingWarning",
    "FailedToSaveError",
    "FeatureError",
    "FileFormatNotSupportedError",
    "GeolocationArrayError",
    "GeometryWarning",
    "InvalidGeometryError",
    "NoDataCollisionWarning",
    "NoDataSentinelWarning",
    "NoDataValueError",
    "NoMeshTopologyError",
    "OGCAPIError",
    "OptionalPackageDoesNotExist",
    "OutOfBoundsError",
    "OverviewTargetError",
    "ReadOnlyError",
    "StacAssetError",
    "StacError",
    "TimeDecodingWarning",
    "UnsupportedAssetError",
    "UnsupportedMeshFormatError",
    "VectorDriverError",
    "VectorTileServerError",
    "WCSError",
    "WFSError",
    "WMSError",
]
