"""Grouped option objects for terrain-RGB export.

`ds.io.to_terrain_rgb` takes flat keywords. They form two independent groups: how
a height becomes a colour, and which tiles are written. Each group is one frozen
dataclass here, and `ds.terrain.to_terrain_rgb` takes the objects directly.

The module is a leaf: it imports nothing from `pyramids`. Everything that needs
GDAL or an array stays in `pyramids.dataset.engines.terrain`.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TerrainEncoding", "TilePyramidSpec"]

_TERRAIN_RGB_ENCODINGS = ("mapbox", "terrarium")
"""Supported terrain-RGB elevation encodings (Mapbox Terrain-RGB / Mapzen Terrarium)."""


@dataclass(frozen=True)
class TerrainEncoding:
    """How an elevation in metres becomes an R, G, B triple.

    `base_val` and `interval` only mean something for the mapbox encoding, so the
    three travel together. The defaults are the Mapbox Terrain-RGB constants.

    Attributes:
        encoding: `"mapbox"` or `"terrarium"`. Case and surrounding spaces are
            ignored; the stored value is the normalised name.
        base_val: Mapbox elevation that maps to RGB `(0, 0, 0)`. Ignored for
            terrarium.
        interval: Mapbox metres per encoded unit. Ignored for terrarium.

    Raises:
        ValueError: `encoding` is not a supported name, or `interval` is not
            positive for the mapbox encoding.

    Examples:
        - The defaults are the Mapbox constants:
            ```python
            >>> from pyramids.dataset.terrain_options import TerrainEncoding
            >>> TerrainEncoding()
            TerrainEncoding(encoding='mapbox', base_val=-10000.0, interval=0.1)

            ```
        - The name is normalised, and an unknown one is refused:
            ```python
            >>> from pyramids.dataset.terrain_options import TerrainEncoding
            >>> TerrainEncoding(" Terrarium ").encoding
            'terrarium'
            >>> TerrainEncoding("rainbow")
            Traceback (most recent call last):
                ...
            ValueError: encoding must be one of ('mapbox', 'terrarium'), got 'rainbow'.

            ```

    See Also:
        - TilePyramidSpec: which tiles are written.
    """

    encoding: str = "mapbox"
    base_val: float = -10000.0
    interval: float = 0.1

    def __post_init__(self) -> None:
        """Normalise the encoding name and refuse a non-positive mapbox interval."""
        name = self.encoding.lower().strip()
        if name not in _TERRAIN_RGB_ENCODINGS:
            raise ValueError(
                f"encoding must be one of {_TERRAIN_RGB_ENCODINGS}, got {name!r}."
            )
        if name == "mapbox" and self.interval <= 0:
            raise ValueError(
                f"interval must be positive for mapbox encoding, got {self.interval}."
            )
        # The dataclass is frozen, so the normalised name is set the only way it can be.
        object.__setattr__(self, "encoding", name)


@dataclass(frozen=True)
class TilePyramidSpec:
    """Which XYZ tiles are written, and how large each one is.

    The resampling method is not part of the group: it also governs the
    reprojection to EPSG:3857, which happens with or without tiles.

    Attributes:
        tile_size: Tile edge in pixels.
        min_zoom: Lowest XYZ zoom level to write.
        max_zoom: Highest XYZ zoom level, or `None` to derive it from the
            source pixel size.

    Raises:
        ValueError: `min_zoom` is negative, or `max_zoom` is below it.

    Examples:
        - The default pyramid starts at zoom 0 and derives its top level:
            ```python
            >>> from pyramids.dataset.terrain_options import TilePyramidSpec
            >>> TilePyramidSpec()
            TilePyramidSpec(tile_size=256, min_zoom=0, max_zoom=None)

            ```
        - A range that cannot produce a tile is refused:
            ```python
            >>> from pyramids.dataset.terrain_options import TilePyramidSpec
            >>> TilePyramidSpec(min_zoom=8, max_zoom=4)
            Traceback (most recent call last):
                ...
            ValueError: max_zoom (4) must be >= min_zoom (8).

            ```

    See Also:
        - TerrainEncoding: how an elevation becomes a colour.
    """

    tile_size: int = 256
    min_zoom: int = 0
    max_zoom: int | None = None

    def __post_init__(self) -> None:
        """Refuse a zoom range that cannot produce tiles."""
        if self.min_zoom < 0:
            raise ValueError(f"min_zoom must be >= 0, got {self.min_zoom}.")
        if self.max_zoom is not None and self.max_zoom < self.min_zoom:
            raise ValueError(
                f"max_zoom ({self.max_zoom}) must be >= min_zoom ({self.min_zoom})."
            )
