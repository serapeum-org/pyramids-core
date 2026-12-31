"""Guard the ``pyramids-lazy`` floor against a compute-backend seam bump.

Core publishes :data:`COMPUTE_BACKEND_API_VERSION` and rejects any backend declaring an
older ``api_version``, telling the user to upgrade the plugin. But what pip actually
resolves is the declared floor, and that floor is unbounded on both sides:
``pyramids-lazy>=0.1.0`` here, ``pyramids-core>=0.79.0`` there, with nothing linking
either to the seam version.

So if the seam is bumped without the floor moving, the dev/CI environments still resolve
the oldest plugin and core rejects it at import. These tests make that pairing explicit,
so the floor bump cannot be forgotten alongside a seam bump.

After the test decouple, core's MAIN envs install no plugin at all — all heavy lazy testing
lives in the pyramids-lazy repo. The only place core declares the backend is the small ``e2e``
dependency-group (for the lazy-plot + chunked-interop smoke tests), so the floor is guarded there,
not in a published extra: the backend is a plugin installed as ``pip install pyramids-lazy``,
exactly like pyramids-eo and pyramids-mesh. The ``e2e`` pixi env maps to that group.
"""

import re
import tomllib
from pathlib import Path

import pytest

from pyramids.base._compute_backend import COMPUTE_BACKEND_API_VERSION

pytestmark = pytest.mark.core

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"

# The first pyramids-lazy release implementing each core compute-backend api_version.
# When COMPUTE_BACKEND_API_VERSION is bumped, add the release that implements the new
# version here and raise the lazy group's floor to match. Verified for 0.1.0 against the
# installed wheel: require_compute_backend().api_version == 2.
FIRST_PLUGIN_RELEASE: dict[int, str] = {2: "0.1.0"}


# The first pyramids-lazy release that composes its install hints locally and no longer imports
# `lazy_extra_hint` from `pyramids.lazy_support` (serapeum-org/pyramids-lazy#20). Verified against
# the published 0.1.1 wheel: zero references to `lazy_extra_hint`, and it carries its own
# `_optional.lazy_hint`. 0.1.0 used it in five modules, which is why the floor moved with the
# deletion -- doing either half alone breaks that plugin at import and takes core's lazy-marked
# suite red.
FIRST_HINT_FREE_PLUGIN_RELEASE: str | None = "0.1.1"


# The first pyramids-lazy release whose backend provides `set_lazy_vector_partition_bytes`
# (serapeum-org/pyramids-lazy#90 / PR #91 -- merged upstream, unreleased when this was recorded).
# `pyramids.base._configure._set_lazy_backend_partition_bytes` reaches that capability by name, so
# until a release carries it `configure_lazy_vector(target_bytes_per_partition=...)` reports the
# knob as not applied for the whole installed base. Verified against the published 0.4.1: it still
# ships `_vector_read.py` and defines no such method, so every release 0.1.0-0.4.1 lacks it. Set
# this to the release that first ships it and raise the lazy group's floor in the same change.
FIRST_PARTITION_SETTER_PLUGIN_RELEASE: str | None = "0.5.0"


# The first pyramids-lazy release whose macOS driver keeps its copy of Arrow to itself
# (serapeum-org/pyramids-lazy#147). Up to 0.7.5 that copy shares its list of file systems with
# `pyarrow`, so opening a local file through `pyarrow` raises `ArrowKeyError`. Up to 0.7.3 even
# `import pyarrow` fails (serapeum-org/pyramids-lazy#137). The suite runs on macOS only on `main`, so
# a pull request cannot see either one.
FIRST_PRIVATE_ARROW_PLUGIN_RELEASE = "0.7.6"


def _lazy_group_floor() -> str:
    """The `>=` floor of the `pyramids-lazy` requirement in the `e2e` group.

    After the test decouple core's MAIN envs install no plugin; the only place core declares
    the backend is the small `e2e` dependency-group (for the lazy-plot + chunked-interop smoke
    tests). So the seam-floor pairing is guarded against that group.
    """
    manifest = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    groups = manifest["dependency-groups"]
    requirements = [
        req
        for req in groups["e2e"]
        if req.replace("_", "-").startswith("pyramids-lazy")
    ]
    assert len(requirements) == 1, (
        f"expected exactly one pyramids-lazy requirement in the e2e group, "
        f"got {requirements!r}"
    )
    match = re.search(r">=\s*([0-9][0-9.]*)", requirements[0])
    assert match is not None, f"no `>=` floor in {requirements[0]!r}"
    return match.group(1)


def _as_tuple(version: str) -> tuple[int, ...]:
    """`"0.1.0"` -> `(0, 1, 0)`, for ordering comparisons."""
    return tuple(int(part) for part in version.split("."))


def test_the_current_seam_version_has_a_recorded_plugin_release():
    """Bumping the seam must record which pyramids-lazy release first implements it."""
    assert COMPUTE_BACKEND_API_VERSION in FIRST_PLUGIN_RELEASE, (
        f"COMPUTE_BACKEND_API_VERSION is {COMPUTE_BACKEND_API_VERSION}, which has no "
        f"recorded pyramids-lazy release. Add it to FIRST_PLUGIN_RELEASE and raise the "
        f"lazy group's floor, or the envs will resolve a plugin core then rejects."
    )


def test_the_lazy_group_floor_covers_the_current_seam_version():
    """The declared floor must exclude plugins too old for the current seam."""
    required = FIRST_PLUGIN_RELEASE[COMPUTE_BACKEND_API_VERSION]
    floor = _lazy_group_floor()

    assert _as_tuple(floor) >= _as_tuple(required), (
        f"the lazy group floors pyramids-lazy at {floor}, but api_version "
        f"{COMPUTE_BACKEND_API_VERSION} needs >= {required}"
    )


def test_the_backend_is_not_published_as_an_extra():
    """The backend is a plugin, so no core extra may claim to install it.

    Reintroducing a `[lazy]` extra would put core back to advertising an install path for
    something it does not own, and would make every hint that names the plugin wrong again.
    """
    manifest = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    extras = manifest["project"]["optional-dependencies"]

    assert "lazy" not in extras, (
        "a `lazy` extra is back in [project.optional-dependencies]; the backend is a plugin "
        "installed as `pip install pyramids-lazy`, and core's MAIN envs install no plugin at all"
    )
    assert "e2e" in manifest["dependency-groups"], (
        "the `e2e` dependency-group is gone; it is the only place core declares the backend "
        "(for the lazy-plot + chunked-interop smoke tests), and the `e2e` pixi env maps to it"
    )


def test_the_deprecated_hint_shim_tracks_the_floor():
    """`lazy_extra_hint` may only be deleted once the floor excludes plugins needing it.

    Test scenario:
        While FIRST_HINT_FREE_PLUGIN_RELEASE is unset, a released pyramids-lazy still
        imports the shim through `pyramids.lazy_support`, so core must keep exporting it.
        Once it is set, the floor must have been raised to that release and the shim must
        be gone -- doing either half alone is the failure this pins.
    """
    from pyramids import lazy_support

    exported = "lazy_extra_hint" in getattr(lazy_support, "__all__", ())

    if FIRST_HINT_FREE_PLUGIN_RELEASE is None:
        assert exported, (
            "lazy_extra_hint was removed from pyramids.lazy_support while "
            "FIRST_HINT_FREE_PLUGIN_RELEASE is still unset. A released pyramids-lazy "
            "imports it, so removing it breaks that plugin at import. Release the "
            "hint-free plugin first, record its version here, and raise the lazy "
            "dependency-group floor in the same change."
        )
    else:
        floor = _lazy_group_floor()
        assert _as_tuple(floor) >= _as_tuple(FIRST_HINT_FREE_PLUGIN_RELEASE), (
            f"the lazy group floors pyramids-lazy at {floor}, which still permits a "
            f"plugin that imports lazy_extra_hint; raise it to "
            f">= {FIRST_HINT_FREE_PLUGIN_RELEASE}"
        )
        assert not exported, (
            "the floor now excludes every plugin that imports lazy_extra_hint, so the "
            "deprecated shim should be deleted from pyramids.base._optional_deps and dropped "
            "from pyramids.lazy_support"
        )


def test_the_partition_setter_capability_tracks_the_floor():
    """The partition knob may only be assumed present once the floor guarantees it.

    Test scenario:
        While FIRST_PARTITION_SETTER_PLUGIN_RELEASE is unset, every published pyramids-lazy
        lacks `set_lazy_vector_partition_bytes`, so core must degrade -- the helper returns
        False rather than raising or assuming. Once it is set, the floor must have been raised
        to that release so the capability is guaranteed and the knob stops being a silent
        no-op. Doing either half alone is the failure this pins.
    """
    import pyramids.base._compute_backend as cb
    from pyramids.base._configure import _set_lazy_backend_partition_bytes

    if FIRST_PARTITION_SETTER_PLUGIN_RELEASE is None:

        class _BackendWithoutTheCapability:
            """A published-plugin shape: current seam version, no partition setter."""

            api_version = cb.COMPUTE_BACKEND_API_VERSION

        original = cb._CACHE
        cb._CACHE = {"lazy": _BackendWithoutTheCapability()}
        try:
            degrades = _set_lazy_backend_partition_bytes(1024) is False
        finally:
            cb._CACHE = original
            cb.clear_compute_backend_cache()

        assert degrades, (
            "core stopped tolerating a backend without set_lazy_vector_partition_bytes while "
            "FIRST_PARTITION_SETTER_PLUGIN_RELEASE is still unset. Every published "
            "pyramids-lazy lacks that capability, so core must report the knob as not applied "
            "instead of raising or assuming. Release the plugin that provides it, record its "
            "version here, and raise the lazy dependency-group floor in the same change."
        )
    else:
        floor = _lazy_group_floor()
        assert _as_tuple(floor) >= _as_tuple(FIRST_PARTITION_SETTER_PLUGIN_RELEASE), (
            f"the lazy group floors pyramids-lazy at {floor}, which still permits a plugin "
            f"without set_lazy_vector_partition_bytes, so configure_lazy_vector's "
            f"target_bytes_per_partition would silently not apply; raise it to "
            f">= {FIRST_PARTITION_SETTER_PLUGIN_RELEASE}"
        )


def test_the_floor_excludes_plugins_that_break_pyarrow_on_macos():
    """The floor must not permit a plugin whose Arrow clashes with pyarrow's on macOS."""
    floor = _lazy_group_floor()

    assert _as_tuple(floor) >= _as_tuple(FIRST_PRIVATE_ARROW_PLUGIN_RELEASE), (
        f"the e2e group floors pyramids-lazy at {floor}, which still permits a macOS wheel that "
        f"stops `pyarrow` opening local files; raise it to >= {FIRST_PRIVATE_ARROW_PLUGIN_RELEASE}"
    )
