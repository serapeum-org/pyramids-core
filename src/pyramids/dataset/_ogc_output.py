"""The last step of the raster OGC readers: reproject what was fetched, and write it."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyramids.dataset.dataset import Dataset


def finish_read(
    dataset: Dataset,
    crs: str | None,
    resample: str,
    output: str | Path | None,
    *,
    cell_size: tuple[float, float] | None = None,
) -> Dataset:
    """Reproject a fetched raster and write it, each only when it was asked for.

    The file is written last, so a failed reprojection leaves none behind.

    Args:
        dataset: The raster as it was fetched.
        crs: CRS to reproject to, or `None` to keep the raster's own.
        resample: Resampling method of the reprojection.
        output: Path of a GeoTIFF to write as well, or `None`.
        cell_size: Pixel size of the reprojected raster, in the units of `crs`. Leave
            it out when the requested resolution was already applied to the fetch: that
            one is in the units of the source, and the raster would be resampled twice.

    Returns:
        The reprojected raster, or `dataset` itself when `crs` is `None`.
    """
    if crs is not None:
        dataset = dataset.spatial.to_crs(crs, method=resample, cell_size=cell_size)
    if output is not None:
        dataset.io.to_file(output)
    return dataset
