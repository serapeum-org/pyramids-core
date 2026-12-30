"""Glyph engine.

Owns the plotting family on a Dataset, accessed as `ds.glyph`. Named after
cleopatra's `ArrayGlyph` / `Scatter` objects, which every plot method builds -- all
drawing is delegated to cleopatra, never done in pyramids (see the repo CLAUDE.md).

`ds.plot` and `ds.animate` are one-call facades over `plot` and `animate` here: `plot` is
required by `pyramids.base.protocols.SpatialObject`, and a protocol looks at the object
itself. `ds.analysis.plot`, `animate`, `plot_histogram` and `plot_vector_field` are facades
over this engine too. The palette itself is stored by the bands, so `set_color_ramp` hands
over to `ds.bands`.
"""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any, Unpack, cast

import numpy as np
from pandas import DataFrame

from pyramids.base._domain import is_stored_no_data
from pyramids.base._optional_deps import (
    extra_hint,
    import_cleopatra_module,
    require_optional,
)
from pyramids.base._packing import apply_unpack
from pyramids.base._plot_backends import (
    forward_kwargs,
    is_colorbar_spec,
    reject_mpl_only_params,
    render_via_backend,
)
from pyramids.base.protocols import as_numpy, is_lazy
from pyramids.dataset._exclude import (
    build_exclude_list,
    require_frame_interval,
    require_one_label_per_frame,
)
from pyramids.dataset._plot_helpers import (
    ModeSpec,
    RenderRequest,
    RgbSpec,
    nonnull_group_kwargs,
    render_array,
)
from pyramids.dataset.engines._base import _Engine
from pyramids.dataset.engines._validate import validate_band_index

if TYPE_CHECKING:
    from cleopatra.basemap.geo import Basemap
    from cleopatra.glyphs.gridded.array_glyph import (
        ArrayGlyph,
        PlotKwargs,
        PointOverlay,
    )
    from cleopatra.glyphs.gridded.vector_glyph import VectorGlyph
    from cleopatra.glyphs.stats.histogram_glyph import HistogramGlyph
    from cleopatra.styling.colorbar import ColorBar
    from cleopatra.styling.colors import Colors
    from cleopatra.styling.params import CellValues, Contour, DataStyle
    from cleopatra.styling.scaling import ColorScaling
    from matplotlib.axes import Axes
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure

    from pyramids.dataset.dataset import (  # noqa: F401  (forward ref in _Engine["Dataset"])
        Dataset,
    )

_MATPLOTLIB_HINT = extra_hint("Drawing a band requires matplotlib.", "viz")


class _Glyph(_Engine["Dataset"]):
    """Plotting operations on a Dataset (delegated to cleopatra)."""

    def plot(
        self,
        band: int | None = None,
        exclude_value: Any | None = None,
        overview: bool | None = False,
        overview_index: int | None = 0,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        colorbar: bool | ColorBar | None = None,
        points: np.ndarray | PointOverlay | None = None,
        kind: str = "auto",
        title: str | None = None,
        color: ColorScaling | None = None,
        contour: Contour | None = None,
        cells: CellValues | None = None,
        data_style: DataStyle | None = None,
        rgb_options: dict | None = None,
        *,
        backend: str = "matplotlib",
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Unpack[PlotKwargs],
    ) -> ArrayGlyph:
        """Plot the values or an overview of a band.

        Settles which band and colours `Dataset.plot` was asked for, or hands the call to another
        backend, and renders. :meth:`pyramids.dataset.Dataset.plot` documents the arguments.

        Returns:
            ArrayGlyph: The cleopatra glyph, or the object of the backend that drew it.

        Raises:
            ValueError: `rgb_options` has an unknown key, or an argument that only matplotlib
                takes was given with another backend.
            TypeError: A colour option, such as `percentile`, was given outside `rgb_options`.
            OptionalPackageDoesNotExist: The backend is not installed.
        """
        if backend != "matplotlib":
            reject_mpl_only_params(
                backend,
                color=color,
                contour=contour,
                cells=cells,
                data_style=data_style,
                points=points,
                overview=overview or None,
                overview_index=overview_index or None,
                colorbar=colorbar if is_colorbar_spec(colorbar) else None,
            )
            forwarded = forward_kwargs(
                band=band,
                exclude_value=exclude_value,
                rgb_options=rgb_options,
                basemap=basemap,
                colorbar=None if is_colorbar_spec(colorbar) else colorbar,
                title=title,
                kind=None if kind == "auto" else kind,
            )
            return cast(
                "ArrayGlyph",
                render_via_backend(self._ds, backend, **forwarded, **kwargs),
            )
        loose = [option.name for option in fields(RgbSpec) if option.name in kwargs]
        if loose:
            raise TypeError(
                f"plot() takes {loose[0]!r} as rgb_options={{{loose[0]!r}: ...}}, not as a "
                "keyword of its own."
            )
        rgb, surface_reflectance, cutoff, percentile = self._ds._unpack_rgb_options(
            rgb_options
        )
        resolved_band, resolved_rgb = self._ds._resolve_plot_band(band, rgb)
        # Spread the explicitly-set cleopatra render groups as their own `**` (not merged
        # into the typed `**kwargs`, whose PlotKwargs TypedDict has no group keys); the
        # unset ones are dropped so they do not override cleopatra's backend default for
        # that group.
        group_kwargs = nonnull_group_kwargs(
            color=color, contour=contour, cells=cells, data_style=data_style
        )
        return self._render_band(
            band=resolved_band,
            exclude_value=exclude_value,
            rgb=RgbSpec(resolved_rgb, surface_reflectance, cutoff, percentile),
            overview=overview,
            overview_index=overview_index,
            basemap=basemap,
            colorbar=colorbar,
            points=points,
            kind=kind,
            title=title,
            fig=fig,
            ax=ax,
            **group_kwargs,
            **kwargs,
        )

    def animate(
        self,
        bands: list[int] | None = None,
        animation_axis_values: Any = None,
        exclude_value: Any | None = None,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        interval: int = 200,
        fig: Figure | None = None,
        ax: Axes | None = None,
        *,
        backend: str = "matplotlib",
        **kwargs: Any,
    ) -> Any:
        """Animate the bands as successive frames.

        :meth:`pyramids.dataset.Dataset.animate` documents the arguments.

        Returns:
            Any: The cleopatra glyph, whose `anim` is the animation, or the object of the backend
            that drew it.

        Raises:
            ValueError: Fewer than two frames, a band that does not exist, a label count that
                does not match the frames, or an `interval` below 1.
        """
        if backend != "matplotlib":
            require_frame_interval(interval)
            forwarded = forward_kwargs(
                bands=bands,
                animation_axis_values=animation_axis_values,
                exclude_value=exclude_value,
                basemap=basemap,
                # interval defaults to 200 ms; forward it only when the user changed it, so a
                # backend keeps its own default frame interval.
                interval=None if interval == 200 else interval,
            )
            return render_via_backend(
                self._ds, backend, animate=True, **forwarded, **kwargs
            )
        return self._animate_bands(
            bands=bands,
            animation_axis_values=animation_axis_values,
            exclude_value=exclude_value,
            basemap=basemap,
            interval=interval,
            fig=fig,
            ax=ax,
            **kwargs,
        )

    def histogram(
        self,
        band: int = 0,
        bins: int = 15,
        exclude_value: Any | None = None,
        ax: Axes | None = None,
        *,
        max_samples: int | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, Axes, dict]:
        """Plot the value distribution of a band as a histogram.

        Backed by cleopatra's
        :class:`~cleopatra.glyphs.stats.histogram_glyph.HistogramGlyph`. The band is
        read into memory, the band's no-data cells, `exclude_value`
        (and any `NaN` for floating-point bands) are dropped, and only the
        remaining valid samples reach the glyph. Requires the `[viz]` extra.

        The histogram is drawn over physical values, as `read_array` returns them: a
        CF-packed band (`scale_factor` / `add_offset`) is unpacked. Its no-data cells
        are found first, against the stored values where the sentinel lives, and only
        then unpacked -- so a packed band's gaps are dropped rather than landing in the
        lowest bucket as the physical number a default read shows there.

        Args:
            band (int, optional):
                Band index to read. Default is `0`.
            bins (int, optional):
                Number of histogram bins. Default is `15`.
            exclude_value (Any, optional):
                An extra value to drop from the samples, in addition to the
                band's no-data cells and `NaN`. Compared against the physical
                values. Default is `None`.
            ax (matplotlib.axes.Axes, optional):
                Draw the histogram into these axes instead of creating them, so it can
                sit in a caller-owned layout. An axes already carries its figure, so
                `ax` on its own is sufficient and there is no separate `fig`
                parameter here. A new figure/axes is created when left unset. Default is
                `None`.
            max_samples (int, optional):
                Opt-in cap on how many pixels are read. When set and the band
                has more than `max_samples` cells, GDAL reads a
                nearest-neighbour **decimated** version (~`max_samples` cells)
                instead of the full band, so a very large raster is histogrammed
                without materialising it whole. The distribution is then
                **approximate** -- a subsample of the pixels, the usual
                expectation for a large raster. `None` (default) reads every
                pixel, so the histogram is exact.
            **kwargs:
                Style options forwarded to the `HistogramGlyph`
                constructor, filtered via
                :meth:`HistogramGlyph.filter_kwargs` so only accepted keys
                are passed.

        Returns:
            tuple:
                `(fig, ax, hist)` from
                :meth:`HistogramGlyph.histogram` — the
                :class:`matplotlib.figure.Figure`, the
                :class:`matplotlib.axes.Axes`, and the histogram `dict`.

        Raises:
            ValueError: If the band has no valid samples left after masking
                the no-data cells, `exclude_value`, and `NaN`, or `max_samples`
                is less than 1.

        Examples:
            - Plot the distribution of a band and reuse the matplotlib
              handles (tagged `+SKIP` — needs the `[viz]` extra):

                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> arr = np.arange(100, dtype="float32").reshape(10, 10)
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> fig, ax, hist = ds.glyph.histogram(band=0, bins=8)  # doctest: +SKIP
                >>> _ = ax.set_title("band 0 distribution")  # doctest: +SKIP

                ```
            - Drop a sentinel value before binning:

                ```python
                >>> arr = np.array([[1.0, 2.0, 99.0], [3.0, 4.0, 99.0]], dtype="float32")
                >>> ds = Dataset.from_array(
                ...     arr,
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> fig, ax, hist = ds.glyph.histogram(band=0, exclude_value=99.0)  # doctest: +SKIP

                ```
        """
        glyph_cls: type[HistogramGlyph] = import_cleopatra_module(
            "cleopatra.glyphs.stats.histogram_glyph"
        ).HistogramGlyph

        # The mask is judged against the stored counts, where the sentinel lives, and
        # the histogram is then drawn over the physical values -- the same order
        # `_domain_read` uses. Masking a physical read against the stored sentinel
        # matched nothing, so every gap landed in the lowest bucket.
        stored = self._ds.analysis._read_decimated(
            band, max_samples, unpack=False
        ).flatten()
        no_data_value = self._ds.no_data_value[band]
        in_domain = ~is_stored_no_data(stored, no_data_value)
        arr = np.asarray(apply_unpack(stored, *self._ds._effective_packing(band)))
        mask = np.ones(arr.shape, dtype=bool)
        if np.issubdtype(arr.dtype, np.floating):
            mask &= ~np.isnan(arr)
        # `is_stored_no_data` rather than a branch on the sentinel's spelling
        # plus an exact `!=`: it answers for a NaN sentinel and a concrete one
        # alike, so the two-branch form collapses -- and every other reader of
        # this band asks the same question through the same predicate, so the
        # histogram cannot count a different set of pixels from the warning
        # printed beside it. Its tolerance is the band dtype's, not a constant:
        # a fixed `rtol=1e-5` masked everything within 0.1 of a -9999 sentinel
        # and within 20 000 of a 2e9 one, so the bars quietly lost real cells.
        mask &= in_domain
        if exclude_value is not None:
            mask &= arr != exclude_value
        values = arr[mask]
        if values.size == 0:
            raise ValueError(
                f"Band {band} has no valid samples to histogram after masking "
                "no-data / exclude_value / NaN."
            )
        glyph = glyph_cls(values, ax=ax, **glyph_cls.filter_kwargs(kwargs))
        result = glyph.histogram(bins=bins)
        return result

    def vector_field(
        self,
        u_band: int = 0,
        v_band: int = 1,
        kind: str = "quiver",
        ax: Axes | None = None,
        **kwargs: Any,
    ) -> tuple[Figure, Axes, Any]:
        """Plot two bands as a 2-component vector field.

        Reads `u_band` and `v_band` as the vector components over the
        dataset's cell-centre coordinate grid (built from the geotransform)
        and renders them via cleopatra's
        :class:`~cleopatra.glyphs.gridded.vector_glyph.VectorGlyph` as arrows, wind barbs,
        or streamlines, coloured by vector magnitude. Requires the `[viz]`
        extra.

        The grid is taken from the dataset's 1-D `x`/`y` cell-centre
        arrays, so an **axis-aligned (unrotated)** geotransform is assumed —
        the rotation terms are ignored, as elsewhere in pyramids' extent-based
        plotting. Orientation is handled, though: `v` is treated as the
        northward (`+y`) component, and because `streamplot` requires
        strictly-increasing coordinates, a descending `x`/`y` (e.g. a
        north-up raster's `y`) is flipped to ascending with the data
        rows/cols mirrored to match — a pure relabelling, so each vector keeps
        its true location for every `kind`, while an already-ascending
        (south-up) axis is left as-is.

        Args:
            u_band (int, optional):
                Band index of the x-component (`u`). Default is `0`.
            v_band (int, optional):
                Band index of the y-component (`v`). Default is `1`.
            kind (str, optional):
                Render kind: `"quiver"` (default), `"barbs"`, or
                `"streamplot"`.
            ax (matplotlib.axes.Axes, optional):
                Draw the vector field into these axes instead of creating them, which is
                what lets it be composed onto a shared map (pair it with
                `add_colorbar=False`). Any layers already on the axes — e.g. a scalar
                :meth:`plot` drawn first — are **preserved**, and the arrows are drawn on
                top rather than clearing them. Because the host is preserved, calling
                `plot_vector_field` again on the same `ax` **adds** another field on
                top rather than replacing the previous one; start from a fresh axes to
                redraw. An axes already carries its figure, so `ax` on its own is
                sufficient and there is no separate `fig` parameter here. A new
                figure/axes is created when left unset. Default is `None`.
            **kwargs:
                Style options forwarded to the `VectorGlyph` constructor,
                filtered via :meth:`VectorGlyph.filter_kwargs` (e.g.
                `density`, `scale`, `cmap`, `add_colorbar`, `thin`).
                `thin=n` draws every nth grid point so a large `quiver` /
                `barbs` grid is not one arrow per cell; it applies to
                `quiver` / `barbs` only — `streamplot` ignores it (with a
                warning), use `density` there. Arrows are coloured by vector
                magnitude through `cmap`. For a single **solid** colour pass
                `color=` a matplotlib colour (e.g. `color="black"`): it is
                turned into a one-colour colormap, so the whole field (arrows,
                barbs, or streamlines) renders in that colour, and the
                otherwise-meaningless magnitude colorbar is suppressed by default
                (equivalent to `cmap=matplotlib.colors.ListedColormap(["black"])`
                with `add_colorbar=False`). `color=` and `cmap=` are
                mutually exclusive. (Unlike :meth:`plot`'s `color=`, which is a
                magnitude `ColorScaling`, here `color=` is a solid matplotlib
                colour.) Pass `add_colorbar=False` when composing onto a shared
                map.

        Returns:
            tuple:
                `(fig, ax, im)` from :meth:`VectorGlyph.plot` — the
                :class:`matplotlib.figure.Figure`, the
                :class:`matplotlib.axes.Axes`, and the mappable coloured by
                vector magnitude.

        Raises:
            ValueError: If `u_band` or `v_band` is out of range for the
                dataset, if `kind` is not one of `"quiver"`, `"barbs"`,
                or `"streamplot"`, if both `color=` and `cmap=` are given
                (they are mutually exclusive), or if `color=` is not a valid
                matplotlib colour.

        Examples:
            - Render a two-band `(u, v)` stack as arrows (tagged `+SKIP`
              — needs the `[viz]` extra):

                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> rng = np.random.default_rng(0)
                >>> uv = rng.standard_normal((2, 6, 6)).astype("float32")
                >>> ds = Dataset.from_array(
                ...     uv,
                ...     geo_ref=GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326),
                ... )
                >>> fig, ax, im = ds.glyph.vector_field(u_band=0, v_band=1, kind="quiver")  # doctest: +SKIP

                ```
            - Draw streamlines without the magnitude colorbar (e.g. to add a
              shared one later):

                ```python
                >>> fig, ax, im = ds.glyph.vector_field(kind="streamplot", add_colorbar=False)  # doctest: +SKIP

                ```
            - Compose the arrows over a scalar map on a shared axes; the scalar
              layer is preserved:

                ```python
                >>> import matplotlib.pyplot as plt  # doctest: +SKIP
                >>> fig, host = plt.subplots()  # doctest: +SKIP
                >>> ds.plot(band=0, fig=fig, ax=host)  # doctest: +SKIP
                >>> ds.glyph.vector_field(u_band=0, v_band=1, ax=host, add_colorbar=False)  # doctest: +SKIP

                ```
            - Draw solid black arrows instead of colouring them by magnitude:

                ```python
                >>> fig, ax, im = ds.glyph.vector_field(u_band=0, v_band=1, color="black")  # doctest: +SKIP

                ```
        """
        glyph_cls: type[VectorGlyph] = import_cleopatra_module(
            "cleopatra.glyphs.gridded.vector_glyph"
        ).VectorGlyph
        mpl_colors = require_optional(
            "matplotlib.colors", _MATPLOTLIB_HINT, return_module=True
        )

        band_count = self._ds.band_count
        for name, idx in (("u_band", u_band), ("v_band", v_band)):
            validate_band_index(
                idx,
                band_count,
                name=name,
                hint=(" plot_vector_field needs two in-range bands (u, v components)."),
            )
        # Solid colour: cleopatra colours the field by magnitude through a
        # colormap and has no scalar `color=` (its `color=` is a magnitude
        # `ColorScaling`), so translate a matplotlib colour (`color="black"`)
        # into a one-colour colormap — the whole field (arrows, barbs, or
        # streamlines) then renders in that colour. Validated here (cheap,
        # data-independent) before the band reads below. The conflict guard keys
        # on a real colormap, not presence, so a caller's `cmap=None` is fine.
        color = kwargs.pop("color", None)
        if color is not None:
            if kwargs.get("cmap") is not None:
                raise ValueError(
                    "pass either color= (a solid arrow colour) or cmap=, not both"
                )
            if not mpl_colors.is_color_like(color):
                raise ValueError(f"color= must be a matplotlib colour, got {color!r}")
            colormap_cls: type[ListedColormap] = mpl_colors.ListedColormap
            kwargs["cmap"] = colormap_cls([color])
            # A single colour has no magnitude scale, so a magnitude colorbar
            # would be misleading; default it off (an explicit add_colorbar wins).
            kwargs.setdefault("add_colorbar", False)
        u = self._ds.io.read_array(band=u_band)
        v = self._ds.io.read_array(band=v_band)
        x = self._ds.x
        y = self._ds.y
        # matplotlib's `streamplot` requires strictly-increasing 1-D
        # coordinates, but a north-up raster's `y` (and occasionally `x`)
        # is descending. Flip the axis to ascending and mirror the data
        # rows/cols so the field stays spatially correct for every kind
        # (`quiver`/`barbs` are direction-agnostic; `streamplot` is not).
        if y[0] > y[-1]:
            y = y[::-1]
            u = u[::-1, :]
            v = v[::-1, :]
        if x[0] > x[-1]:
            x = x[::-1]
            u = u[:, ::-1]
            v = v[:, ::-1]
        xx, yy = np.meshgrid(x, y)
        glyph = glyph_cls(xx, yy, u, v, ax=ax, **glyph_cls.filter_kwargs(kwargs))
        # A caller-supplied `ax` is a host to compose onto (e.g. a scalar map
        # drawn first), which is the documented reason the parameter exists. Tell
        # cleopatra (>=0.39.0) to keep the host's existing artists instead of
        # clearing the axes; when we create our own axes there is nothing to
        # preserve, so composition stays off.
        result: tuple[Figure, Axes, Any] = glyph.plot(kind=kind, compose=ax is not None)
        return result

    def set_color_ramp(self, *args: Any, **kwargs: Any) -> None:
        """Write a colour ramp onto a band's palette.

        The palette belongs to the band, so :meth:`pyramids.dataset.engines.bands._Bands.set_color_ramp`
        writes it and documents the arguments.

        Raises:
            ReadOnlyError: The dataset is opened read-only on-disk.
        """
        self._ds._require_writable("set a color ramp")
        return self._ds.bands.set_color_ramp(*args, **kwargs)

    def _render_band(
        self,
        band: int,
        exclude_value: Any | None = None,
        rgb: RgbSpec | None = None,
        overview: bool | None = False,
        overview_index: int | None = 0,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        *,
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Any,
    ) -> ArrayGlyph:
        """Render one band, already resolved.

        What :meth:`plot` ends in, and what `NetCDFBase.plot` calls for a slice it has pinned.
        :meth:`pyramids.dataset.engines.analysis._Analysis.plot` is the public form and documents the
        arguments.
        """
        rgb = rgb or RgbSpec()
        # Each band's sentinel in the units the plotted array is in. `plot` reads
        # through `read_array`, so on a packed band the gap holds `-98.49`, and the
        # stored `-9999` handed to cleopatra masked nothing: the gap was drawn as
        # data and squeezed the whole valid range into the top of the colormap.
        no_data_value = [
            np.nan if value is None else value
            for value in (
                self._ds.analysis._physical_no_data(index)
                for index in range(self._ds.band_count)
            )
        ]
        # `coords` is the PR-3 curvilinear kwarg; the helper handles the
        # mutually-exclusive `extent` swap. `facet_kwargs` (PR-4) is
        # forwarded by `NetCDFBase.plot` to switch the helper to the
        # `mode="facet"` branch; the pre-built stack arrives alongside as
        # `_facet_stack` and its spatial extent as `_extent` (the facet
        # stack is *injected*, not read from `self._ds`, so the engine
        # can't derive the extent from `self._ds.total_bounds` — the caller must
        # supply it). `_chunks` (PR-5) is injected by `NetCDFBase.plot` to
        # switch the static-plot read path to the dask-backed lazy read;
        # only the rendered slice is materialised.
        coords = kwargs.pop("coords", None)
        facet_kwargs = kwargs.pop("facet_kwargs", None)
        facet_stack = kwargs.pop("_facet_stack", None)
        injected_extent = kwargs.pop("_extent", None)
        chunks = kwargs.pop("_chunks", None)
        mode = "facet" if facet_kwargs else "plot"
        arr = self._resolve_plot_array(
            band, rgb.rgb, overview, overview_index, mode, facet_stack, chunks
        )
        exclude_value = build_exclude_list(no_data_value[band], exclude_value)
        # On the self-read paths (`mode="plot"` / `_chunks`) the data and
        # the extent both come from `self._ds`. On the injected-stack path
        # (`mode="facet"`) the caller passes `_extent` so the panels are
        # placed at the stack's own spatial domain rather than implicitly
        # trusting that it matches `self._ds.total_bounds`.
        effective_extent = (
            injected_extent
            if injected_extent is not None
            else list(self._ds.total_bounds)
        )
        # Render a paletted band through its GDAL colour table (#913): build a discrete
        # colormap from the palette and hand it to cleopatra as an explicit `cmap` plus a
        # boundary-norm `color=ColorScaling.boundary(bounds=...)` (cleopatra 0.30 moved the
        # colour scale onto the typed group). Only the single-band static path (no `rgb`,
        # no facet) carries a palette, and an explicit `cmap` / `color` from the caller
        # wins over it.
        if (
            mode == "plot"
            and not rgb.is_set
            and kwargs.get("cmap") is None
            and kwargs.get("color") is None
        ):
            # Read only the resolved band's colour table, not every band's — the
            # full-dataset `color_table` rebuilds a row per entry for all bands.
            band_color_table = self._ds.bands._get_color_table(band=band)
            if not band_color_table.empty:
                scaling_cls: type[ColorScaling] = import_cleopatra_module(
                    "cleopatra.styling.scaling"
                ).ColorScaling
                cmap, bounds = self._palette_colormap(band_color_table)
                kwargs["cmap"] = cmap
                kwargs["color"] = scaling_cls.boundary(bounds=bounds)
        return render_array(
            RenderRequest(
                arr=arr,
                extent=effective_extent,
                coords=coords,
                exclude_value=exclude_value,
                rgb=rgb,
                mode=ModeSpec(mode=mode, facet_kwargs=facet_kwargs),
                ax=ax,
                fig=fig,
                basemap=basemap,
                basemap_epsg=self._ds.epsg,
                basemap_crs_wkt=self._ds.crs,
            ),
            **kwargs,
        )

    def _animate_bands(
        self,
        bands: list[int] | None = None,
        animation_axis_values: Any = None,
        exclude_value: Any | None = None,
        basemap: bool | str | dict[str, Any] | Basemap | None = None,
        interval: int = 200,
        fig: Figure | None = None,
        ax: Axes | None = None,
        **kwargs: Any,
    ) -> Any:
        """Animate a raster's bands with cleopatra.

        :meth:`pyramids.dataset.engines.analysis._Analysis.animate` is the public form and documents
        the arguments.
        """
        require_frame_interval(interval)
        count = self._ds.band_count
        selected = list(range(count)) if bands is None else list(bands)
        if len(selected) < 2:
            raise ValueError(
                f"animate() needs at least two frames, but {len(selected)} band(s) were "
                f"selected of the raster's {count}. Use plot() for a single band."
            )
        for index in selected:
            if not 0 <= index < count:
                raise ValueError(
                    f"animate() got band {index}, which is out of range for a raster with "
                    f"{count} band(s)."
                )
        labels = (
            list(selected)
            if animation_axis_values is None
            else list(animation_axis_values)
        )
        require_one_label_per_frame(len(labels), len(selected))
        full = np.asarray(self._ds.io.read_array(band=None))
        if full.ndim == 2:
            # A single-band raster reads back 2-D, and `bands=[0, 0]` passes the frame-count
            # check above by repeating that band - so this is reachable, not defensive.
            full = full[np.newaxis, ...]
        stack = full[selected, ...]
        # One sentinel masks the whole stack — the first selected band's — because the animate
        # path takes a single `exclude_value` for every frame. That is right for the ordinary
        # raster whose bands share a no-data value; a raster whose bands declare *different*
        # sentinels would need per-frame masking, which cleopatra's animate mode does not take.
        # Use the *physical* sentinel: cleopatra compares `exclude_value` against the physical
        # `read_array` values, so a stored sentinel misses every gap on a CF-packed band.
        no_data_sentinel = self._ds.analysis._physical_no_data(selected[0])
        masked = build_exclude_list(no_data_sentinel, exclude_value)
        return render_array(
            RenderRequest(
                arr=stack,
                extent=list(self._ds.total_bounds),
                exclude_value=masked or None,
                mode=ModeSpec(mode="animate", animation_axis_values=labels),
                ax=ax,
                fig=fig,
                basemap=basemap,
                basemap_epsg=self._ds.epsg,
                basemap_crs_wkt=self._ds.crs,
            ),
            interval=interval,
            **kwargs,
        )

    def _resolve_plot_array(
        self,
        band: int,
        rgb: list[int] | None,
        overview: bool | None,
        overview_index: int | None,
        mode: str,
        facet_stack: Any,
        chunks: Any,
    ) -> Any:
        """Resolve the array to render for :meth:`plot`.

        - `mode="facet"`: use the caller-injected `_facet_stack`.
        - `_chunks` injected: lazy-read and materialise only the requested band
          (see :meth:`_read_plot_lazy_array`).
        - otherwise: eager-read the band — or the full `(bands, rows, cols)`
          array when `rgb` is set so cleopatra can pick the colour channels —
          from an overview when `overview` is truthy.
        """
        if mode == "facet":
            arr = facet_stack
        elif chunks is not None:
            arr = self._read_plot_lazy_array(band, chunks)
        else:
            read_band = None if rgb is not None else band
            if overview:
                arr = self._ds.io.read_overview_array(
                    band=read_band,
                    overview_index=(
                        overview_index if overview_index is not None else 0
                    ),
                )
            else:
                arr = self._ds.io.read_array(band=read_band)
        return arr

    def _read_plot_lazy_array(self, band: int, chunks: Any) -> np.ndarray:
        """Lazy-read path for :meth:`plot` (`_chunks` injected by `NetCDFBase.plot`).

        Builds a dask array of the variable and materialises only the requested
        slice. `read_array(chunks=...)` keeps the variable's native
        `(d0, ..., rows, cols)` shape, so a >2-D result is reshaped to
        `(-1, rows, cols)` to match the eager `read_array` band flattening
        before `band` indexes it; only that band's chunks are computed.
        """
        # NOT `io.read_array`: the lazy read of a variable is `NetCDFBase.read_array`, whose
        # `nc.io` engine builds the dask-backed one; the raster IO engine's read
        # has no lazy backend hook and would raise OptionalPackageDoesNotExist.
        lazy = self._ds._read_array(chunks=chunks)
        if not is_lazy(lazy):
            result = lazy if band is None else lazy[band]
        elif lazy.ndim > 2:
            lazy = lazy.reshape(-1, *lazy.shape[-2:])
            result = as_numpy(lazy[band])
        else:
            result = as_numpy(lazy)
        return cast(np.ndarray, result)

    @staticmethod
    def _process_color_table(color_table: DataFrame) -> DataFrame:
        colors_cls: type[Colors] = import_cleopatra_module(
            "cleopatra.styling.colors"
        ).Colors

        # if the color_table does not contain the red, green, and blue columns, assume it has one column with
        # the color as hex and then, convert the color to rgb.
        if all(elem in color_table.columns for elem in ["red", "green", "blue"]):
            color_df = color_table.loc[:, ["values", "red", "green", "blue"]]
        elif "color" in color_table.columns:
            color = colors_cls(color_table["color"].tolist())
            color_rgb = color.to_rgb(normalized=False)
            color_df = DataFrame(columns=["values"])
            color_df["values"] = color_table["values"].to_list()
            color_df.loc[:, ["red", "green", "blue"]] = color_rgb
        else:
            raise ValueError(
                f"color_table must contain either red, green, blue, or color columns. given columns are: "
                f"{color_table.columns}"
            )
        if "alpha" not in color_table.columns:
            color_df.loc[:, "alpha"] = 255
        else:
            color_df.loc[:, "alpha"] = color_table["alpha"]
        return color_df

    @staticmethod
    def _palette_colormap(color_table: DataFrame) -> tuple[Any, list[float]]:
        """Build a colormap + boundary edges from a GDAL colour table.

        Normalises the `[values, red, green, blue, alpha]` colour table (via
        :meth:`_process_color_table`) into a matplotlib `ListedColormap` carrying the
        palette's exact colours, and derives the `BoundaryNorm` bin edges from
        cleopatra's `category_boundaries`. The colormap is handed to cleopatra as an
        explicit `cmap` with `color=ColorScaling.boundary(bounds=...)` so a paletted
        raster renders through its own colours — pyramids only builds the mapping; cleopatra
        draws it.

        cleopatra renders with `BoundaryNorm(bounds, ncolors=256)`, so the palette is
        turned into a **256-entry step lookup** whose slots are filled by asking that
        exact norm which slot each class maps to and placing the class's colour there.
        Each class then indexes its own exact, opaque colour regardless of the
        palette's value range. (A fixed round-trip formula mis-indexes once the
        densified entry count exceeds ~131, because the norm stretches regions to slots
        by truncation; a `LinearSegmentedColormap` would instead interpolate between
        stops, bleeding alpha toward GDAL's transparent `(0, 0, 0, 0)` gap-filler
        entries — GDAL densifies a colour table to `0..maxvalue`.) An exact
        one-swatch-per-class rendering with a discrete legend would need a first-class
        categorical colour-table API on cleopatra's `ArrayGlyph`; see the follow-up
        tracked for #913.

        Args:
            color_table (DataFrame):
                The band's colour table — `values` plus `red`/`green`/`blue`
                (and optional `alpha`), or a hex `color` column. Must be non-empty
                (the plot path only calls this once a colour table is present).

        Returns:
            tuple[matplotlib.colors.ListedColormap, list[float]]:
                The 256-entry step colormap and the `len(values) + 1` ascending
                boundary edges, sorted by colour-table value.
        """
        cleo_colors = import_cleopatra_module("cleopatra.styling.colors")
        mpl_colors = require_optional(
            "matplotlib.colors", _MATPLOTLIB_HINT, return_module=True
        )
        norm_cls: type[BoundaryNorm] = mpl_colors.BoundaryNorm
        colormap_cls: type[ListedColormap] = mpl_colors.ListedColormap

        processed = _Glyph._process_color_table(color_table).sort_values("values")
        rgba = (
            processed[["red", "green", "blue", "alpha"]].to_numpy(dtype=float) / 255.0
        )
        values = [float(v) for v in processed["values"].to_list()]
        bounds = cleo_colors.category_boundaries(values)
        norm = norm_cls(bounds, 256)
        slots = np.asarray(norm(np.asarray(values))).astype(int)
        lut = np.tile(rgba[0], (256, 1))
        lut[slots] = rgba
        cmap = colormap_cls(lut)
        return cmap, bounds
