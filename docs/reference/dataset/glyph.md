# Plotting

```mermaid
flowchart LR
    GL(("Glyph<br/>ds.glyph"))
    GL --> RA["<b>the raster</b><br/>plot · animate"]
    GL --> ST["<b>its values</b><br/>histogram · vector_field"]
    GL --> CO["<b>its palette</b><br/>set_color_ramp"]
```

`ds.glyph` holds every plotting operation of a raster. Drawing goes through
[cleopatra](https://github.com/serapeum-org/cleopatra), which the `[viz]` extra installs. `plot` and `animate` return
cleopatra's glyph, `histogram` and `vector_field` the matplotlib figure and axes with what was drawn.

- `ds.plot(...)` and `ds.animate(...)` are the same calls on the dataset itself. Their arguments are documented on
  [`Dataset`](index.md).
- On a NetCDF, `nc.glyph.plot` and `nc.glyph.animate` choose a variable and its dimensions instead of a band, as
  `nc.plot` and `nc.animate` do. See [plotting a NetCDF](../netcdf/plot.md).
- `ds.analysis.plot_histogram` and `ds.analysis.plot_vector_field` are other names for `histogram` and `vector_field`.

::: pyramids.dataset.engines._Glyph
    options:
        show_root_heading: true
        show_source: true
