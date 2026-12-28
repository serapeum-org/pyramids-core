"""The last step of the raster OGC readers: reproject what was fetched, and write it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyramids.base._ogc_options import OgcOutput

if TYPE_CHECKING:
    from pyramids.dataset.dataset import Dataset


def finish_read(
    dataset: Dataset,
    output: OgcOutput,
    *,
    cell_size: tuple[float, float] | None = None,
) -> Dataset:
    """Reproject a fetched raster and write it, each only when it was asked for.

    The file is written last, so a failed reprojection leaves none behind.

    Args:
        dataset: The raster as it was fetched.
        output: The CRS to reproject to, the resampling method and the path to write to.
        cell_size: Pixel size of the reprojected raster, in the units of `output.crs`.
            Leave it out when the requested resolution was already applied to the fetch:
            that one is in the units of the source, and the raster would be resampled
            twice.

    Returns:
        The reprojected raster, or `dataset` itself when `output.crs` is `None`.
    """
    if output.crs is not None:
        dataset = dataset.spatial.to_crs(
            output.crs, method=output.resample, cell_size=cell_size
        )
    if output.path is not None:
        dataset.io.to_file(output.path)
    return dataset
