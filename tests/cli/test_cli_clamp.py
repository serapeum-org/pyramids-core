"""The `clip` value-clamp verb on the raster, nc and collection CLI groups (#1854).

`Dataset.analysis.clip` and `NetCDF.analysis.clip` exist in Python, but no CLI group except
`mesh` exposed a clamp. The only route was `raster calc "np.clip(A, lo, hi)"`, which hands the
raw band to the expression and so lifts a declared no-data cell to the lower bound -- the same
gap corruption #1851 fixed on the collection.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core


@pytest.fixture
def gappy(tmp_path) -> str:
    """A 2x2 raster of 0/10/20 whose first cell is a declared `-9999` gap."""
    arr = np.array([[-9999.0, 0.0], [10.0, 20.0]], dtype=np.float32)
    dataset = Dataset.from_array(
        arr,
        geo_ref=GeoReference(top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326),
        no_data_value=-9999.0,
    )
    path = str(tmp_path / "gappy.tif")
    dataset.io.to_file(path)
    return path


class TestRasterClip:
    """`pyramids raster clip`."""

    def test_it_clamps(self, gappy, tmp_path):
        """Values are bounded into `[--lower, --upper]`."""
        out = str(tmp_path / "o.tif")
        assert main(["raster", "clip", gappy, out, "--lower", "2", "--upper", "6"]) == 0
        values = Dataset.read_file(out).io.read_array()
        inside = values[values != -9999.0]
        assert inside.min() >= 2.0 and inside.max() <= 6.0

    def test_a_gap_stays_a_gap(self, gappy, tmp_path):
        """The sentinel survives, where `calc "np.clip(A, 2, 6)"` lifts it to the floor."""
        out = str(tmp_path / "o.tif")
        assert main(["raster", "clip", gappy, out, "--lower", "2", "--upper", "6"]) == 0
        assert Dataset.read_file(out).io.read_array()[0][0] == -9999.0

    def test_it_refuses_an_existing_output(self, gappy, tmp_path, capsys):
        """Without `--overwrite` an existing output is refused, not silently replaced.

        The verb registers `--overwrite`, so skipping the guard made that flag dead and the
        command destructive by default -- it replaced the file either way.
        """
        out = tmp_path / "exists.tif"
        payload = b"not a raster, but it is in the way"
        out.write_bytes(payload)
        assert (
            main(["raster", "clip", gappy, str(out), "--lower", "2", "--upper", "6"])
            != 0
        )
        assert "already exists" in capsys.readouterr().err
        assert out.read_bytes() == payload, "the existing file must be untouched"

    def test_overwrite_replaces_it(self, gappy, tmp_path):
        """With `--overwrite` the existing output is replaced, so the flag does something."""
        out = str(tmp_path / "exists.tif")
        assert main(["raster", "clip", gappy, out, "--lower", "2", "--upper", "6"]) == 0
        assert (
            main(
                [
                    "raster",
                    "clip",
                    gappy,
                    out,
                    "--lower",
                    "3",
                    "--upper",
                    "5",
                    "--overwrite",
                ]
            )
            == 0
        )
        values = Dataset.read_file(out).io.read_array()
        inside = values[values != -9999.0]
        assert inside.max() <= 5.0, "the second run's bounds must be the ones on disk"

    def test_crop_still_crops(self, gappy, tmp_path):
        """The sibling verb is untouched: `clip` clamps, `crop` subsets."""
        out = str(tmp_path / "c.tif")
        assert main(["raster", "crop", gappy, out, "--bbox", "0", "0", "1", "1"]) == 0


class TestCollectionClip:
    """`pyramids collection clip`, over a stack."""

    def test_it_clamps_every_timestep(self, tmp_path):
        """Each raster in the folder is bounded, and each keeps its gaps."""
        folder = tmp_path / "stack"
        folder.mkdir()
        for index, fill in enumerate((0.0, 10.0, 20.0)):
            arr = np.full((2, 2), fill, dtype=np.float32)
            arr[0, 0] = -9999.0
            Dataset.from_array(
                arr,
                geo_ref=GeoReference(
                    top_left_corner=(0.0, 2.0), cell_size=1.0, epsg=4326
                ),
                no_data_value=-9999.0,
            ).io.to_file(str(folder / f"g{index}.tif"))
        out = tmp_path / "out"
        assert (
            main(
                [
                    "collection",
                    "clip",
                    str(folder / "*.tif"),
                    str(out),
                    "--lower",
                    "2",
                    "--upper",
                    "6",
                ]
            )
            == 0
        )
        written = sorted(out.glob("*.tif"))
        assert len(written) == 3
        for path in written:
            values = Dataset.read_file(str(path)).io.read_array()
            assert values[0][0] == -9999.0
            inside = values[values != -9999.0]
            assert inside.min() >= 2.0 and inside.max() <= 6.0


class TestNcClip:
    """`pyramids nc clip`, which needs a named variable."""

    _NC = "tests/data/netcdf/cf__5v__1d4-4d1__y-asc.nc"

    def test_it_clamps_the_named_variable(self, tmp_path):
        """`--var` picks the variable; its values come back inside the bounds."""
        out = str(tmp_path / "o.nc")
        assert (
            main(
                [
                    "nc",
                    "clip",
                    self._NC,
                    out,
                    "--var",
                    "temperature",
                    "--lower",
                    "250",
                    "--upper",
                    "260",
                ]
            )
            == 0
        )

        written = NetCDFBase.read_file(out)
        values = written.get_variable(list(written.variables)[0]).io.read_array()
        inside = values[np.isfinite(values)]
        assert inside.min() >= 250.0 and inside.max() <= 260.0, (
            f"the written variable must be bounded, got {inside.min()}..{inside.max()}"
        )

    def test_a_labeled_array_variable_is_refused(self, tmp_path, capsys):
        """A variable GDAL cannot expose as a raster plane is refused with a clear reason.

        `get_variable` returns a `LabeledArray` for those, which carries no engines, so
        reaching for `.analysis` would be an AttributeError without the guard.
        """
        out = str(tmp_path / "o.nc")
        assert (
            main(
                [
                    "nc",
                    "clip",
                    "tests/data/netcdf/cf__48v__1d17-3d21-4d10__y-asc.nc",
                    out,
                    "--var",
                    "hyai",
                    "--lower",
                    "0",
                    "--upper",
                    "1",
                ]
            )
            != 0
        )
        assert "not exposable as a raster plane" in capsys.readouterr().err

    def test_var_is_required(self, tmp_path):
        """Without `--var` argparse refuses, because a container cannot be clamped."""
        out = str(tmp_path / "o.nc")
        with pytest.raises(SystemExit):
            main(["nc", "clip", self._NC, out, "--lower", "250", "--upper", "260"])
