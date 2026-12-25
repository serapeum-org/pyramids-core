"""The one ``warnings.warn`` stacklevel helper: blame the first frame outside pyramids.

A counted ``stacklevel=`` is silently wrong the moment a façade, an engine hop, or a helper is
added or removed on the path to a warning, and a warning that names a pyramids source line instead
of the user's is both useless to read and unfilterable by ``module=``. Walking out to the first
frame whose file is outside the package lands on the caller for every entry point, and -- unlike
``warnings.warn(skip_file_prefixes=...)`` -- needs no Python 3.12.

``base/`` is the codebase's home for cross-hierarchy free functions, so the six copies that had
drifted apart collapse here (#1961): four compared a raw ``co_filename`` and so mis-blamed on a
lowercased Windows drive letter (``c:\\...`` against the resolved ``C:\\...``) and on a sibling
distribution whose name merely starts with ``pyramids`` (``pyramids_lazy``); the normalisation and
trailing separator below fix both.
"""

from __future__ import annotations

import os
import sys
from types import FrameType

# The pyramids package directory, normcased and with a trailing separator. ``normcase`` makes the
# prefix test case-insensitive where the filesystem is (so a lowercased Windows drive letter still
# matches); the trailing separator stops a sibling like ``.../pyramids_lazy/`` from matching by
# prefix, which would otherwise blame the plugin's caller rather than the plugin line. The root is
# built with ``abspath`` (not ``resolve``) so it is normalised exactly as the frame filenames are
# below -- ``resolve`` would follow symlinks a frame's ``co_filename`` does not, and the prefix test
# would then miss under a symlinked install.
_PYRAMIDS_ROOT = (
    os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    + os.sep
)


def _caller_stacklevel(default: int = 2) -> int:
    """Return the ``warnings.warn`` stacklevel that blames the first frame outside pyramids.

    A method reachable both directly (``ds.io.method()``) and through a façade (``ds.method()``)
    differs by a frame, so a hard-coded ``stacklevel`` is right for one route and wrong for the
    other -- pointing at a pyramids source file, or overshooting into the caller's caller. Walking
    out of the package instead is correct for every entry point, and keeps ``warnings`` de-dup
    (``__warningregistry__`` keys on the attributed module) anchored to the user's module.

    Args:
        default: Returned when every frame on the stack is inside pyramids -- a doctest or an
            internal caller, where there is no user frame to blame.

    Returns:
        int: The stacklevel to pass to :func:`warnings.warn` from the function that calls this.
        ``1`` means that function's own line.
    """
    depth = 1
    frame: FrameType | None = sys._getframe(1)
    while frame is not None:
        resolved = os.path.normcase(os.path.abspath(frame.f_code.co_filename))
        if not resolved.startswith(_PYRAMIDS_ROOT):
            return depth
        frame = frame.f_back
        depth += 1
    return default
