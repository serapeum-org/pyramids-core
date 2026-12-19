"""`DatasetCollection.clip` clamps every timestep, preserving each one's gaps (#1851).

The stack could crop but not clamp: `_ColAnalysis` carried `apply`, `merge` and
`extract_series` only, while `Dataset`, `NetCDF` and `MeshDataset` all have `analysis.clip`.
The one stand-in, `analysis.apply` with `np.clip`, hands the raw band to the ufunc, so a
declared no-data cell is clamped like data and a gap silently becomes a measurement.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection

pytestmark = pytest.mark.core


@pytest.fixture
def gappy_files(tmp_path):
    """Three 2x2 rasters whose first cell is a declared `-9999` gap, values 0/10/20."""
    paths = []
    for index, fill in enumerate((0.0, 10.0, 20.0)):
        arr = np.full((2, 2), fill, dtype=np.float32)
        arr[0, 0] = -9999.0
        dataset = Dataset.from_array(
            arr,
            geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
            no_data_value=-9999.0,
        )
        path = str(tmp_path / f"g{index}.tif")
        dataset.io.to_file(path)
        paths.append(path)
    return paths


class TestCollectionClip:
    """`dc.analysis.clip` and the `DatasetCollection.clip` behind it."""

    def test_the_accessor_exposes_clip(self, gappy_files):
        """`analysis.clip` exists, alongside the `spatial.crop` the stack already had."""
        cube = DatasetCollection.from_files(gappy_files)
        assert callable(cube.analysis.clip)
        assert callable(cube.spatial.crop)

    def test_it_clamps_every_timestep(self, gappy_files):
        """Each layer is bounded into `[min, max]`, not just the first."""
        cube = DatasetCollection.from_files(gappy_files)
        clamped = cube.analysis.clip(2.0, 6.0)
        for index, layer in enumerate(clamped.datasets):
            values = layer.io.read_array()
            inside = values[values != -9999.0]
            assert inside.min() >= 2.0, f"timestep {index} below the floor"
            assert inside.max() <= 6.0, f"timestep {index} above the ceiling"

    def test_a_gap_stays_a_gap_on_every_timestep(self, gappy_files):
        """The declared sentinel survives, where `apply(np.clip)` would lift it to the floor."""
        cube = DatasetCollection.from_files(gappy_files)
        clamped = cube.analysis.clip(2.0, 6.0)
        for index, layer in enumerate(clamped.datasets):
            assert layer.io.read_array()[0][0] == -9999.0, (
                f"timestep {index}'s gap was clamped into data"
            )

    def test_it_validates_its_bounds(self, gappy_files):
        """A crossed pair is refused, as on every other class."""
        cube = DatasetCollection.from_files(gappy_files)
        with pytest.raises(ValueError):
            cube.analysis.clip(6.0, 2.0)
