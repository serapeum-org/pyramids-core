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
from pyramids.dataset.engines.io import _IO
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


@pytest.mark.parametrize(
    "option", ["rgb", "surface_reflectance", "cutoff", "percentile"]
)
@pytest.mark.parametrize("spelling", ["facade", "engine"])
def test_a_colour_option_outside_rgb_options_is_refused(byte_raster, option, spelling):
    """It has one place, and the message says which."""
    plot = byte_raster.plot if spelling == "facade" else byte_raster.glyph.plot
    with pytest.raises(TypeError, match=f"rgb_options={{'{option}': ...}}"):
        plot(**{option: 2})


class TestAnimate:
    """What `ds.glyph.animate` does with the bands it is given."""

    @pytest.fixture
    def three_bands(self) -> Dataset:
        """A 4 x 4 raster of three bands, each filled with its index."""
        values = np.repeat(np.arange(3, dtype="float32"), 16).reshape(3, 4, 4)
        geo_ref = GeoReference(top_left_corner=(0, 4), cell_size=1.0, epsg=4326)
        return Dataset.from_array(values, geo_ref=geo_ref)

    @pytest.mark.parametrize(
        "bands, message",
        [([1], "at least two frames, but 1 band"), ([0, 7], "band 7, which is out")],
    )
    def test_a_choice_of_bands_it_cannot_animate(self, three_bands, bands, message):
        """Refused before anything is read or drawn."""
        with pytest.raises(ValueError, match=message):
            three_bands.glyph.animate(bands=bands)

    @pytest.mark.parametrize("backend", ["matplotlib", "another"])
    def test_an_interval_below_one(self, three_bands, monkeypatch, backend):
        """Refused before the bands are read, whichever backend is to draw them (#2098)."""
        reads = []
        monkeypatch.setattr(
            _IO, "read_array", lambda *args, **kwargs: reads.append(kwargs)
        )
        with pytest.raises(ValueError, match="interval must be >= 1, got 0"):
            three_bands.glyph.animate(interval=0, backend=backend)
        assert reads == [], f"the raster was read: {reads}"

    @pytest.mark.plot
    def test_one_band_can_be_every_frame(self, byte_raster):
        """A single-band raster reads back without a band axis, which the frames need."""
        glyph = byte_raster.glyph.animate(bands=[0, 0])
        np.testing.assert_array_equal(np.asarray(glyph.arr).shape, (2, 4, 4))

    @pytest.mark.plot
    def test_the_analysis_spelling_is_the_same_call(self, three_bands):
        """`ds.analysis.animate` stays as a facade."""
        glyph = three_bands.analysis.animate(bands=[0, 2], interval=50)
        assert glyph.anim._interval == 50


class TestLazyPlotRead:
    """`_read_plot_lazy_array`, for each thing a chunked read can answer with."""

    class Lazy:
        """The least that counts as a lazy array."""

        dask = None

        def __init__(self, values: np.ndarray) -> None:
            self.values, self.shape, self.ndim = values, values.shape, values.ndim

        def compute(self) -> np.ndarray:
            return self.values

    @pytest.mark.parametrize("wrap", [Lazy, np.asarray], ids=["lazy", "eager"])
    def test_a_plane_is_the_band(self, byte_raster, monkeypatch, wrap):
        """One plane is drawn as it is; an eager answer is indexed by band."""
        plane = np.arange(16.0).reshape(4, 4)
        answer = wrap(plane if wrap is self.Lazy else plane[np.newaxis])
        monkeypatch.setattr(byte_raster, "_read_array", lambda chunks: answer)
        read = byte_raster.glyph._read_plot_lazy_array(0, "auto")
        np.testing.assert_array_equal(read, plane)


def test_a_netcdf_reads_the_named_variable_and_refuses_another():
    """`nc.io` owns the read behind `nc.read_array`, for a container and for a variable."""
    values = np.arange(24, dtype="float32").reshape(2, 3, 4)
    container = NetCDFBase.from_array(
        values,
        geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
        variable_name="t",
    )
    np.testing.assert_array_equal(container.read_array("t", band=1), values[1])
    variable = container.get_variable("t")
    with pytest.raises(ValueError, match="already pinned to variable 't'"):
        variable.read_array("other")
