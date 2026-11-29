"""`Dataset.create` absorbs `create_empty`; `create_empty` becomes a deprecated alias (issue #1691).

Pins the unified v1 contract: `create` keeps `columns` naming, gains keyword defaults
(`dtype`/`bands`/`geo_ref`/`options`), stamps a no-data sentinel by default (no driver-garbage
readback), and offers the out-of-core allocation `create_empty` had; `create_empty` keeps working
as a thin `DeprecationWarning` facade that forwards to `create`.
"""

import numpy as np
import pytest

from pyramids.base._domain import DEFAULT_NO_DATA_VALUE
from pyramids.dataset import Dataset, GeoReference


class TestCreateUnified:
    """`create` is the single dimensions-first factory with keyword defaults."""

    def test_bare_create_stamps_the_default_sentinel(self):
        """`create(rows, columns)` with no `no_data_value` now stamps DEFAULT_NO_DATA_VALUE."""
        ds = Dataset.create(2, 3)
        assert ds.no_data_value[0] == DEFAULT_NO_DATA_VALUE
        assert (ds.rows, ds.columns, ds.band_count) == (2, 3, 1)

    def test_keyword_defaults_bands_and_dtype(self):
        """`dtype`/`bands` default to float32/1 and geo_ref is optional (identity transform)."""
        ds = Dataset.create(2, 2)
        assert ds.band_count == 1
        assert tuple(ds.geotransform) == (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)

    def test_positional_dtype_bands_still_bind(self):
        """The historical positional `create(rows, columns, dtype, bands)` call still works."""
        ds = Dataset.create(2, 3, "int16", 2, geo_ref=GeoReference(epsg=4326))
        assert (ds.band_count, ds.dtype[0]) == (2, "int16")

    def test_columns_is_the_param_name_not_cols(self):
        """The axis keyword is `columns` (matching the property), not `cols`."""
        ds = Dataset.create(rows=2, columns=4)
        assert ds.columns == 4
        with pytest.raises(TypeError):
            Dataset.create(rows=2, cols=4)

    def test_options_without_path_raises(self):
        """`options` without a `path` is refused (they apply only to a disk driver)."""
        with pytest.raises(ValueError, match="options"):
            Dataset.create(2, 2, options=["TILED=YES"])

    def test_explicit_none_nodata_stays_unstamped(self):
        """Passing `no_data_value=None` still opts out of the sentinel."""
        ds = Dataset.create(2, 2, no_data_value=None)
        assert ds.no_data_value[0] is None


class TestCreateEmptyDeprecated:
    """`create_empty` survives as a deprecated alias forwarding to `create`."""

    def test_emits_deprecation_warning(self):
        """Calling `create_empty` warns and points at `create`."""
        with pytest.warns(DeprecationWarning, match="create"):
            Dataset.create_empty(2, 3)

    def test_still_allocates_with_cols_and_defaults(self):
        """The facade keeps its `cols` keyword and stamps the default sentinel."""
        with pytest.warns(DeprecationWarning):
            ds = Dataset.create_empty(2, 3, dtype="float32")
        assert (ds.rows, ds.columns) == (2, 3)
        assert ds.no_data_value[0] == DEFAULT_NO_DATA_VALUE

    def test_write_window_roundtrip_through_facade(self):
        """A window scattered into a create_empty raster reads back (behaviour preserved)."""
        from pyramids.dataset import Window

        with pytest.warns(DeprecationWarning):
            ds = Dataset.create_empty(4, 4, dtype="float32")
        ds.write_array(
            np.arange(4, dtype="float32").reshape(2, 2), window=Window(1, 1, 2, 2)
        )
        assert ds.read_array(window=[1, 1, 2, 2]).tolist() == [[0.0, 1.0], [2.0, 3.0]]
