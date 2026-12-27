"""The plotting family is owned by `ds.glyph`, and the other spellings are facades over it (#2059)."""

import inspect
import os
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pytest

from pyramids.dataset import Dataset, GeoReference
from pyramids.dataset.engines.analysis import _Analysis
from pyramids.dataset.engines.glyph import _Glyph
from pyramids.errors import ReadOnlyError
from pyramids.netcdf import NetCDFBase
from pyramids.netcdf.netcdf import _NetCDFGlyph, _NetCDFIO


@pytest.fixture
def byte_raster() -> Dataset:
    arr = np.arange(16, dtype="uint8").reshape(4, 4)
    return Dataset.from_array(
        arr,
        geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
    )


def test_accessor_is_a_glyph_engine(byte_raster: Dataset):
    assert isinstance(byte_raster.glyph, _Glyph)


@pytest.mark.parametrize(
    "name", ["plot", "animate", "histogram", "vector_field", "set_color_ramp"]
)
def test_glyph_exposes_the_plotting_family(byte_raster: Dataset, name: str):
    assert callable(getattr(byte_raster.glyph, name))


@pytest.mark.plot  # set_color_ramp goes through require_cleopatra
def test_set_color_ramp_via_glyph_writes_the_palette(byte_raster: Dataset):
    byte_raster.glyph.set_color_ramp(start_value=0, end_value=15, colormap="viridis")
    assert byte_raster.bands.color_table is not None


def test_set_color_ramp_refuses_a_read_only_file(byte_raster: Dataset, tmp_path):
    """Checked before the bands engine is asked, so nothing is half written."""
    path = str(tmp_path / "ramp.tif")
    byte_raster.io.to_file(path)
    dataset = Dataset.read_file(path)
    with pytest.raises(ReadOnlyError, match="set a color ramp"):
        dataset.glyph.set_color_ramp(start_value=0, end_value=15, colormap="viridis")


@pytest.mark.parametrize(
    "facade, owner",
    [
        (Dataset.plot, _Glyph.plot),
        (Dataset.animate, _Glyph.animate),
        (_Analysis.plot, _Glyph._render_band),
        (_Analysis.animate, _Glyph._animate_bands),
        (_Analysis.plot_histogram, _Glyph.histogram),
        (_Analysis.plot_vector_field, _Glyph.vector_field),
        (NetCDFBase.plot, _NetCDFGlyph.plot),
        (NetCDFBase.animate, _NetCDFGlyph.animate),
        (NetCDFBase.read_array, _NetCDFIO._read_variable),
    ],
    ids=lambda member: member.__qualname__,
)
def test_a_facade_takes_what_its_engine_takes(facade, owner):
    """The signature is written on both, so an argument added to one of them has to reach the other."""
    assert inspect.signature(facade) == inspect.signature(owner)


@pytest.mark.plot
@pytest.mark.parametrize(
    "through_engine, through_facade",
    [
        (lambda ds: ds.glyph.plot(band=1), lambda ds: ds.plot(band=1)),
        (lambda ds: ds.glyph.animate(), lambda ds: ds.animate()),
        (
            lambda ds: ds.glyph.histogram(bins=4),
            lambda ds: ds.analysis.plot_histogram(bins=4),
        ),
        (
            lambda ds: ds.glyph.vector_field(),
            lambda ds: ds.analysis.plot_vector_field(),
        ),
    ],
    ids=["plot", "animate", "histogram", "vector_field"],
)
def test_the_engine_draws_what_the_facade_draws(through_engine, through_facade):
    """Pixel for pixel, whichever way it was reached."""
    values = np.arange(48, dtype="float32").reshape(3, 4, 4)
    geo_ref = GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326)
    dataset = Dataset.from_array(values, geo_ref=geo_ref)
    drawn = []
    for draw in (through_engine, through_facade):
        result = draw(dataset)
        figure = result[0] if isinstance(result, tuple) else result.fig
        figure.canvas.draw()
        drawn.append(np.asarray(figure.canvas.buffer_rgba()).copy())
    np.testing.assert_array_equal(*drawn)


@pytest.mark.plot
@pytest.mark.parametrize("draw", [lambda ds: ds.plot(), lambda ds: ds.glyph.plot()])
def test_the_inferred_rgb_warning_points_at_the_caller(draw):
    """Both routes, though one is a call deeper than the other."""
    dataset = Dataset.from_array(
        np.ones((3, 4, 4), dtype="uint8"),
        geo_ref=GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326),
        no_data_value=None,
    )
    dataset.bands.band_color = {0: "red", 1: "undefined", 2: "undefined"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        draw(dataset)
    implicit = [w.filename for w in caught if "implicit Sentinel-2" in str(w.message)]
    assert implicit == [__file__]
