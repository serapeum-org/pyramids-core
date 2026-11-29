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

from pyramids.base._errors import DriverNotExistError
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

    def test_cog_matches_scalar_cog_write(self, collection, tmp_path):
        """Each stack COG holds the same cells as an independent per-slice scalar COG write.

        The oracle is the scalar `Dataset.to_file(driver="COG")` on `iloc(i)`, NOT `to_cog_stack`
        (which now forwards to this very call), so the comparison can actually detect a
        convergence regression.
        """
        via_to_file = collection.to_file(str(tmp_path / "stack"), driver="cog")
        for i, p in enumerate(via_to_file):
            ref = tmp_path / f"ref_{i}.tif"
            collection.iloc(i).io.to_file(str(ref), driver="COG")
            a = Dataset.read_file(str(p))
            b = Dataset.read_file(str(ref))
            np.testing.assert_array_equal(
                np.asarray(a.io.read_array(squeeze=True)),
                np.asarray(b.io.read_array(squeeze=True)),
            )
            a.close()
            b.close()


class TestToFileGuards:
    """The new guards on `to_file` raise clearly instead of writing nonsense."""

    def test_cog_with_nonzero_band_raises(self, collection, tmp_path):
        """`driver="cog"` with a non-zero band raises ValueError (a COG writes every band)."""
        with pytest.raises(ValueError, match="band must be 0"):
            collection.to_file(str(tmp_path / "x"), driver="cog", band=1)

    def test_driver_options_without_cog_raises(self, collection, tmp_path):
        """Extra keyword options are refused unless the driver is COG."""
        with pytest.raises(TypeError, match="unexpected keyword"):
            collection.to_file(
                str(tmp_path / "x"), driver="geotiff", compression="zstd"
            )

    def test_t_placeholder_in_pattern_raises(self, collection, tmp_path):
        """A `{t}` placeholder in `to_file`'s pattern raises directly, not only via the facade."""
        with pytest.raises(ValueError, match=r"\{t\}"):
            collection.to_file(str(tmp_path / "x"), driver="cog", pattern="s_{t}.tif")

    def test_explicit_path_list(self, collection, tmp_path):
        """An explicit per-timestep path list writes each file and returns the paths."""
        targets = [
            str(tmp_path / f"explicit_{i}.tif") for i in range(collection.time_length)
        ]
        paths = collection.to_file(targets)
        assert [str(p) for p in paths] == targets
        assert all(Path(t).exists() for t in targets)

    def test_explicit_list_creates_missing_parent(self, collection, tmp_path):
        """An explicit path list whose parent directory is absent creates it before writing."""
        parent = tmp_path / "missing" / "deep"
        targets = [str(parent / f"e_{i}.tif") for i in range(collection.time_length)]
        paths = collection.to_file(targets)
        assert parent.exists()
        assert all(Path(p).exists() for p in paths)

    def test_wrong_length_path_list_raises(self, collection, tmp_path):
        """A path list whose length differs from the cube's time length raises ValueError."""
        with pytest.raises(ValueError, match="does not equal number of rasters"):
            collection.to_file([str(tmp_path / "only_one.tif")])

    def test_extensionless_noncog_driver_raises(self, collection, tmp_path):
        """A non-COG driver with no catalog extension still refuses the directory form."""
        with pytest.raises(DriverNotExistError, match="no file extension"):
            collection.to_file(str(tmp_path / "memdir"), driver="MEM")

    def test_cog_explicit_list_nontif_raises(self, collection, tmp_path):
        """`driver="cog"` with non-.tif explicit paths refuses rather than mislabeling (M1)."""
        targets = [str(tmp_path / f"s_{i}.asc") for i in range(collection.time_length)]
        with pytest.raises(ValueError, match=r"end in \.tif"):
            collection.to_file(targets, driver="cog")

    def test_cog_pattern_nontif_raises(self, collection, tmp_path):
        """`driver="cog"` with a non-.tif pattern refuses rather than mislabeling (M1)."""
        with pytest.raises(ValueError, match=r"end in \.tif"):
            collection.to_file(str(tmp_path / "d"), driver="cog", pattern="x_{i}.dat")

    def test_pattern_with_extensionless_driver_ok(self, collection, tmp_path):
        """A pattern supplies the name, so an extension-less non-COG driver is not rejected (L1)."""
        paths = collection.to_file(
            str(tmp_path / "mempat"), driver="MEM", pattern="x_{i:04d}.tif"
        )
        assert len(paths) == collection.time_length
        assert all(Path(p).exists() for p in paths)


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
