"""The GDAL settings under which a remote raster is read into a dataset or a collection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

from pyramids.base._errors import UnsupportedAssetError
from pyramids.base.remote import asset_read_env, cloud_config_from_env


class TypedHref(str):
    """An href that carries the media type its STAC asset declares.

    The type says how to read a file whose name has no extension, so it stays with the href through
    the calls between resolving it and opening it.

    Attributes:
        media_type: The declared type, or `None` when the asset declares none.
    """

    media_type: str | None

    def __new__(cls, href: str, media_type: str | None = None) -> TypedHref:
        """Create the href with its media type, which a copy or a pickle restores afterwards."""
        typed = super().__new__(cls, href)
        typed.media_type = media_type
        return typed

    @classmethod
    def rewritten(cls, href: str, declared: str) -> TypedHref:
        """Return a rewritten or signed `href` with the media type of the one it came from."""
        return cls(href, getattr(declared, "media_type", None))


def read_env(
    hrefs: str | Sequence[str], gdal_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Return the GDAL options to read these hrefs with.

    The shared remote-read options are added only when every href is a GeoTIFF or a JPEG2000 file,
    by its declared media type or else by its extension, as in `load_asset`. Any other file may need
    sidecars that those options hide, so one such href leaves all of them with the signer's options
    alone.

    Args:
        hrefs: The resolved, already signed href or hrefs read together.
        gdal_env: The signer's GDAL options.

    Returns:
        dict[str, str]: The options to install around the read, or to store on a collection that
        reads the hrefs later.
    """
    # Imported here because `pyramids.stac` imports `pyramids.dataset`.
    from pyramids.stac._loader import _engine_for

    paths = [hrefs] if isinstance(hrefs, str) else hrefs
    try:
        fast_read = all(
            _engine_for(getattr(path, "media_type", None), path) == "gdal"
            for path in paths
        )
    except UnsupportedAssetError:
        # Neither the type nor the extension names a reader, but GDAL may still open the file.
        fast_read = False
    return asset_read_env(hrefs, gdal_env, fast_read=fast_read)


def read_config(
    hrefs: str | Sequence[str], gdal_env: Mapping[str, str] | None = None
) -> AbstractContextManager[Any]:
    """Return the context that installs `read_env` around one read of these hrefs."""
    return cloud_config_from_env(read_env(hrefs, gdal_env), path=hrefs)
