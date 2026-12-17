"""Renames from the naming-cleanup refactor: new names work, old names deprecate."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.engines.cell import _Cell

REF = GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326)


def _ds() -> Dataset:
    """A tiny 1-band raster covering x in [0, 3], y in [-2, 0]."""
    return Dataset.from_array(np.arange(6.0).reshape(1, 2, 3), geo_ref=REF)


class TestFillDomainRename:
    """`fill` is renamed to `fill_domain` (it writes the data cells, not the gaps)."""

    def test_fill_domain_returns_dataset(self):
        """`fill_domain` writes the domain cells and returns a Dataset."""
        out = _ds().analysis.fill_domain(5)
        assert isinstance(out, Dataset)


class TestNearestCellRename:
    """`map_to_array_coordinates` -> `nearest_cell`; `array_to_map_coordinates` removed."""

    def test_the_cell_engine_carries_the_lookup(self):
        """`nearest_cell` went too at 0.90.0; `cell.rowcol(points, clip=True)` replaced it.

        Test scenario:
            This asserted `hasattr(Dataset, "nearest_cell")` while that was the new name. #1645
            removed the flat member in turn, so the lookup is checked where it now lives -- the
            rename this class documents still happened, one hop further along.
        """
        assert hasattr(_Cell, "rowcol")
        assert not hasattr(Dataset, "nearest_cell")

    def test_array_to_map_coordinates_removed(self):
        """The duplicate of `xy` is gone (hard removed, no alias)."""
        assert not hasattr(Dataset, "array_to_map_coordinates")

    def test_rowcol_is_warning_free_on_the_table_path(self):
        """The canonical call emits no DeprecationWarning of its own."""
        ds = _ds()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            ds.cell.rowcol(pd.DataFrame({"x": [0.5], "y": [-0.5]}), clip=True)


class TestMetadataRename:
    """The `meta_data` family collapses to one-word `metadata` names, old names deprecate."""

    def test_metadata_reads_the_default_domain(self):
        """`metadata` returns the default-domain mapping."""
        assert _ds().metadata == {}

    def test_get_metadata_matches_metadata_on_a_base_dataset(self):
        """On a base Dataset the default domain of `get_metadata` equals `metadata`."""
        ds = _ds()
        assert ds.get_metadata() == ds.metadata

    def test_band_metadata_is_one_mapping_per_band(self):
        """`band_metadata` returns one mapping per band."""
        assert _ds().bands.metadata == [{}]


class TestBboxCollapsedIntoTotalBounds:
    """`bbox` is deprecated in favour of the canonical `total_bounds` (same box)."""

    def test_total_bounds_is_the_canonical_array(self):
        """`total_bounds` returns the box `[minx, miny, maxx, maxy]` as an ndarray."""
        tb = _ds().total_bounds
        assert isinstance(tb, np.ndarray)
        assert tb.tolist() == [0.0, -2.0, 3.0, 0.0]
