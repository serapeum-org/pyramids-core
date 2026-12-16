"""Spatial operations: crop, to_crs, reproject_variable, warped_view, resample."""

import warnings

import pytest

from pyramids.netcdf import NetCDF, NetCDFBase
from tests.netcdf.samples.conftest import TOS

pytestmark = pytest.mark.core


def test_crop_bbox_reduces_extent(sample):
    """``crop(bbox=...)`` shrinks the spatial extent of the variables."""
    nc = NetCDFBase.read_file(sample(TOS))
    try:
        full_cols = nc.get_variable("tos").shape[-1]
        cropped = nc.crop(bbox=(0, -40, 60, 40))
        assert cropped.get_variable("tos").shape[-1] < full_cols
    finally:
        nc.close()


def test_to_crs_reprojects_variables(sample):
    """``to_crs`` reprojects the container's variables to the target CRS."""
    nc = NetCDFBase.read_file(sample(TOS))
    try:
        assert nc.get_variable("tos").epsg == 4326
        reprojected = nc.to_crs(3857)
        assert reprojected.get_variable("tos").epsg == 3857
    finally:
        nc.close()


def test_reproject_variable_updates_crs(sample):
    """``reproject_variable`` reprojects one variable in place on a file-backed container (issue #587)."""
    nc = NetCDFBase.read_file(sample(TOS))
    try:
        result = nc.reproject_variable("tos", 3857)
        assert result.get_variable("tos").epsg == 3857
    finally:
        nc.close()


def test_warped_view_changes_crs(sample):
    """``warped_view`` yields a reprojected view of the container."""
    nc = NetCDFBase.read_file(sample(TOS))
    try:
        view = nc.get_variable("tos").spatial.to_crs(3857, multithread=True)
        assert isinstance(view, NetCDFBase)
        assert view.epsg == 3857
    finally:
        nc.close()


def test_warped_view_on_a_root_container_raises_without_warning(sample):
    """A root container is rejected, and rejecting it says nothing about deprecation.

    The deprecation notice sits after the container guard, so a call that is going to be
    refused raises exactly as it did before — the caller gets one clear error rather than a
    warning about a method they are being told not to use this way anyway.
    """
    nc = NetCDF.read_file(sample(TOS))
    try:
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="single variable"):
                nc.spatial.to_crs(3857, multithread=True)
        leaked = [w for w in records if issubclass(w.category, DeprecationWarning)]
        assert leaked == [], (
            f"a refused call should not warn, got {[str(w.message) for w in leaked]}"
        )
    finally:
        nc.close()


def test_resample_changes_cell_size(sample):
    """``resample`` changes the cell size of a variable view (regression for issue #588)."""
    nc = NetCDFBase.read_file(sample(TOS))
    try:
        original = nc.cell_size
        resampled = nc.get_variable("tos").resample(original * 2)
        assert resampled.cell_size == pytest.approx(original * 2)
    finally:
        nc.close()
