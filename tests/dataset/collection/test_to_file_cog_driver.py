"""`DatasetCollection.to_file(driver="cog")` routing + `to_cog_stack` deprecation (issue #1686).

The stack writer historically refused `driver="cog"` (a hard `DriverNotExistError`) while the scalar
`Dataset.to_file(driver="COG")` accepted it; `to_cog_stack` was the bespoke workaround. These tests pin the v1
convergence: `"cog"`/`"COG"` is a first-class driver on the collection writer too, `to_file` returns the written
paths, and `to_cog_stack` survives as a deprecated facade.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyramids.dataset import Dataset, DatasetCollection

pytestmark = pytest.mark.core


@pytest.fixture(scope="module")
def collection(rasters_folder_path: str) -> DatasetCollection:
    """A DatasetCollection built from the shared MSWEP raster fixture folder."""
    return DatasetCollection.from_files(rasters_folder_path, date_format="%Y.%m.%d")


class TestToFileCogDriver:
    """`to_file` accepts the COG driver and routes each slice through the COG writer."""

    def test_cog_driver_writes_one_cog_per_slice(self, collection, tmp_path):
        """`to_file(dir, driver="cog")` writes one valid COG per timestep instead of raising."""
        out = tmp_path / "cogdir"
        paths = collection.to_file(str(out), driver="cog")
        assert len(paths) == collection.time_length
        for p in paths:
            ds = Dataset.read_file(str(p))
            assert ds.cog.is_cog is True
            ds.close()

    def test_cog_driver_is_case_insensitive(self, collection, tmp_path):
        """The GDAL short name "COG" resolves to the same COG routing as "cog"."""
        paths = collection.to_file(str(tmp_path / "upper"), driver="COG")
        assert len(paths) == collection.time_length
        assert all(Path(p).exists() for p in paths)

    def test_geotiff_path_returns_written_paths(self, collection, tmp_path):
        """`to_file` now returns the list of written paths (was `None`)."""
        paths = collection.to_file(str(tmp_path / "gtiff"), driver="geotiff")
        assert isinstance(paths, list)
        assert len(paths) == collection.time_length
        assert all(isinstance(p, Path) for p in paths)

    def test_cog_matches_to_cog_stack_values(self, collection, tmp_path):
        """A COG written via `to_file(driver="cog")` holds the same cells as `to_cog_stack`."""
        via_to_file = collection.to_file(
            str(tmp_path / "a"), driver="cog", pattern="{name}_{i:04d}.tif"
        )
        with pytest.warns(DeprecationWarning):
            via_stack = collection.to_cog_stack(str(tmp_path / "b"))
        for p_file, p_stack in zip(via_to_file, via_stack):
            a = Dataset.read_file(str(p_file))
            b = Dataset.read_file(str(p_stack))
            np.testing.assert_array_equal(
                np.asarray(a.io.read_array(squeeze=True)),
                np.asarray(b.io.read_array(squeeze=True)),
            )
            a.close()
            b.close()


class TestToCogStackDeprecated:
    """`to_cog_stack` is kept as a deprecated facade preserving its exact filenames."""

    def test_emits_deprecation_warning(self, collection, tmp_path):
        """Calling `to_cog_stack` warns that `to_file(driver="cog")` is the replacement."""
        with pytest.warns(DeprecationWarning, match="to_file"):
            collection.to_cog_stack(str(tmp_path / "dep"))

    def test_default_filenames_preserved(self, collection, tmp_path):
        """The facade keeps its `slice_0000.tif` naming and collision-safe default."""
        with pytest.warns(DeprecationWarning):
            paths = collection.to_cog_stack(str(tmp_path / "names"))
        assert paths[0].name == "slice_0000.tif"
        assert paths[1].name == "slice_0001.tif"
