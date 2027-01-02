"""Per-band mask-flag value object, and the mask that the bands of a raster share.

Every GDAL raster band has a mask whose *nature* is described by a bitmask of
``GMF_*`` flags. :class:`MaskFlags` decodes that bitmask into four booleans so a
caller can tell *why* a band is (or is not) masked — e.g. an explicit no-data
value vs. an alpha band vs. a fully-valid band.

:func:`counted_cells` and :func:`give_mask` read and write the one mask that the bands
of a raster can share. It marks the cells without data where no value is free for that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from osgeo import gdal

if TYPE_CHECKING:
    from pyramids.dataset.window import Window


def counted_cells(
    raster: gdal.Dataset, window: Window | None = None
) -> np.ndarray | None:
    """The cells that count, for a raster whose bands share a mask.

    Args:
        raster: The raster to ask.
        window: The cells to ask about. All of them when `None`.

    Returns:
        np.ndarray | None: `True` for a cell that holds data. `None` when the bands have no
        mask of their own, so a no-data value, an alpha band or nothing marks the gaps.
    """
    band = raster.GetRasterBand(1)
    counted = None
    if band.GetMaskFlags() == gdal.GMF_PER_DATASET:
        read = () if window is None else window.to_read_args()
        counted = band.GetMaskBand().ReadAsArray(*read) != 0
    return counted


def has_alpha(raster: gdal.Dataset) -> bool:
    """Whether the last band of a raster is an alpha band, which marks its empty cells.

    Args:
        raster: The raster to ask.

    Returns:
        bool: `True` for an image such as RGBA.
    """
    last = raster.GetRasterBand(raster.RasterCount)
    return bool(last.GetColorInterpretation() == gdal.GCI_AlphaBand)


def carry_alpha(source: gdal.Dataset, target: gdal.Dataset) -> None:
    """Make the last band of a raster an alpha band when that of its source is one.

    A raster that is built anew from the cells of an image does not know it, and GDAL warps
    the alpha band of an image only into a raster that has one.

    Args:
        source: The image.
        target: The raster that is made from it, which is changed in place.
    """
    if has_alpha(source) and source.RasterCount == target.RasterCount:
        target.GetRasterBand(target.RasterCount).SetColorInterpretation(
            gdal.GCI_AlphaBand
        )


def give_mask(raster: gdal.Dataset, counted: np.ndarray) -> None:
    """Give the bands of a raster one mask.

    Args:
        raster: The raster, which is changed in place.
        counted: `True` for a cell that holds data.
    """
    raster.CreateMaskBand(gdal.GMF_PER_DATASET)
    raster.GetRasterBand(1).GetMaskBand().WriteArray(
        np.where(counted, 255, 0).astype("uint8")
    )


@dataclass(frozen=True)
class MaskFlags:
    """The decoded GDAL mask flags of a raster band.

    Args:
        all_valid: Every pixel is valid; the band has no mask (``GMF_ALL_VALID``).
        per_dataset: The mask is shared by every band of the dataset
            (``GMF_PER_DATASET``).
        alpha: The mask comes from an alpha band (``GMF_ALPHA``).
        nodata: The mask is derived from the band's no-data value
            (``GMF_NODATA``).

    Examples:
        - A fully-valid band:
            ```python
            >>> from pyramids.dataset._mask import MaskFlags
            >>> flags = MaskFlags(all_valid=True, per_dataset=False, alpha=False, nodata=False)
            >>> flags.all_valid
            True

            ```
    """

    all_valid: bool
    per_dataset: bool
    alpha: bool
    nodata: bool
