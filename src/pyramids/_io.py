"""Back-compat re-export of the source-open dispatcher, now in :mod:`pyramids.base._io` (#1967).

``read_file`` and its archive-resolution / error-branding / option-normalisation machinery moved one
layer down into ``pyramids.base`` so the ``base`` file-manager openers can share the one dispatcher
without importing *up* into a root module. This module re-exports every name consumers reference, so
existing ``from pyramids._io import ...`` and ``pyramids._io.<name>`` references keep resolving
unchanged. The ``X as X`` form marks each as a deliberate re-export.
"""

from __future__ import annotations

from pyramids.base._io import COMPRESSED_FILES_EXTENSIONS as COMPRESSED_FILES_EXTENSIONS
from pyramids.base._io import DOES_NOT_SUPPORT_INTERNAL as DOES_NOT_SUPPORT_INTERNAL
from pyramids.base._io import MemoryFile as MemoryFile
from pyramids.base._io import _archive_dir_vsi as _archive_dir_vsi
from pyramids.base._io import _archive_members as _archive_members
from pyramids.base._io import _get_gzip_path as _get_gzip_path
from pyramids.base._io import _get_tar_path as _get_tar_path
from pyramids.base._io import _get_zip_path as _get_zip_path
from pyramids.base._io import _infer_archive_kind as _infer_archive_kind
from pyramids.base._io import _is_gzip as _is_gzip
from pyramids.base._io import _is_resolved_vsi as _is_resolved_vsi
from pyramids.base._io import _is_tar as _is_tar
from pyramids.base._io import _is_zip as _is_zip
from pyramids.base._io import _member_at as _member_at
from pyramids.base._io import _only_member_suffix as _only_member_suffix
from pyramids.base._io import _parse_path as _parse_path
from pyramids.base._io import _raise_open_error as _raise_open_error
from pyramids.base._io import _resolve_read_path as _resolve_read_path
from pyramids.base._io import _vsi_member_path as _vsi_member_path
from pyramids.base._io import archive_dir_vsi as archive_dir_vsi
from pyramids.base._io import archive_members as archive_members
from pyramids.base._io import bytes_to_gdal as bytes_to_gdal
from pyramids.base._io import extract_from_gz as extract_from_gz
from pyramids.base._io import extract_tar as extract_tar
from pyramids.base._io import insert_space as insert_space
from pyramids.base._io import new_vsimem_path as new_vsimem_path
from pyramids.base._io import normalize_open_options as normalize_open_options
from pyramids.base._io import read_file as read_file
from pyramids.base._io import read_vsi_bytes as read_vsi_bytes
from pyramids.base._io import silent_unlink as silent_unlink
from pyramids.base._io import to_ascii as to_ascii

__all__ = [
    "COMPRESSED_FILES_EXTENSIONS",
    "DOES_NOT_SUPPORT_INTERNAL",
    "MemoryFile",
    "archive_dir_vsi",
    "archive_members",
    "bytes_to_gdal",
    "extract_from_gz",
    "extract_tar",
    "insert_space",
    "new_vsimem_path",
    "normalize_open_options",
    "read_file",
    "read_vsi_bytes",
    "silent_unlink",
    "to_ascii",
]
