# fetch — OGC web-service access (WMS / WCS / WFS)

Commands follow the `pyramids <domain> [<subsystem>] <verb>` convention. Run `pyramids fetch --help` for the live
listing and `pyramids fetch <subsystem> --help` for a subsystem. An unknown verb prints a *did you mean …?*
suggestion.

## Command tree

- `ogc-coverages` — read an OGC API Coverages subset to a raster
- `wcs` — pull a WCS coverage window to a raster
- `wfs` — pull WFS features to a vector file
- `wms` — render a WMS map window to a raster
- `wmts` — crop a WMTS tile-pyramid window to a raster

## Credentials

A service behind HTTP Basic auth takes `--auth USER PASSWORD`. To keep the password out of the shell history, put it in
a `pyramids.yaml` instead, next to any other option you do not want to repeat:

```yaml
fetch:
  wcs:
    auth: ["user", "password"]
    timeout: 120
```

The entry belongs to the command, not to a host: `pyramids fetch wcs` sends these credentials to every endpoint it is
given. Run it with `pyramids --no-config fetch wcs ...` for a service that should not see them.

## Core verbs

Reached directly as `pyramids fetch <verb>`.

#### `pyramids fetch ogc-coverages`

read an OGC API Coverages subset to a raster

```text
pyramids fetch ogc-coverages [-h] [--auth USER PASSWORD] [--timeout TIMEOUT] [--overwrite] --coverage COVERAGE
                             --bbox MINX MINY MAXX MAXY [--resolution RESOLUTION] [--coverage-crs COVERAGE_CRS]
                             [--output-crs OUTPUT_CRS] [--resample RESAMPLE] endpoint output
```

| argument | | description |
|---|---|---|
| `endpoint` | required | OGC API landing-page / base URL |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--auth` | optional | credentials for HTTP Basic auth; the config file can hold them instead |
| `--timeout` | optional | HTTP timeout in seconds (default: 60) |
| `--overwrite` | optional | replace the output if it already exists |
| `--coverage` | **required** | coverage identifier |
| `--bbox` | **required** | request window, in lon/lat |
| `--resolution` | optional | output pixel size in the coverage's native CRS units, approximately |
| `--coverage-crs` | optional | coverage CRS when the service omits one or names an unknown one |
| `--output-crs` | optional | reproject the result to this CRS |
| `--resample` | optional | resampling method (default: nearest) |

#### `pyramids fetch wcs`

pull a WCS coverage window to a raster

```text
pyramids fetch wcs [-h] [--auth USER PASSWORD] [--timeout TIMEOUT] [--overwrite] --coverage COVERAGE
                   --bbox MINX MINY MAXX MAXY [--crs CRS] [--resolution RESOLUTION] [--coverage-crs COVERAGE_CRS]
                   [--output-crs OUTPUT_CRS] [--resample RESAMPLE] [--wcs-format WCS_FORMAT] [--version VERSION]
                   endpoint output
```

| argument | | description |
|---|---|---|
| `endpoint` | required | WCS endpoint URL |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--auth` | optional | credentials for HTTP Basic auth; the config file can hold them instead |
| `--timeout` | optional | HTTP timeout in seconds (default: 60) |
| `--overwrite` | optional | replace the output if it already exists |
| `--coverage` | **required** | coverage identifier |
| `--bbox` | **required** | request window, in the CRS of --crs |
| `--crs` | optional | CRS of --bbox (default: EPSG:4326) |
| `--resolution` | optional | output pixel size in units of --output-crs, or of the coverage's own CRS without it |
| `--coverage-crs` | optional | coverage CRS when the service omits one or names an unknown one |
| `--output-crs` | optional | reproject the result to this CRS |
| `--resample` | optional | resampling method (default: nearest) |
| `--wcs-format` | optional | GDAL PreferredFormat of the response (default: chosen by GDAL) |
| `--version` | optional | protocol version to request, e.g. 1.0.0 |

#### `pyramids fetch wfs`

pull WFS features to a vector file

```text
pyramids fetch wfs [-h] [--auth USER PASSWORD] [--timeout TIMEOUT] [--overwrite] --typename TYPENAME
                   [--bbox MINX MINY MAXX MAXY] [--output-crs OUTPUT_CRS] [--driver DRIVER] [--version VERSION]
                   endpoint output
```

| argument | | description |
|---|---|---|
| `endpoint` | required | WFS endpoint URL |
| `output` | required | destination vector path |

| option | | description |
|---|---|---|
| `--auth` | optional | credentials for HTTP Basic auth; the config file can hold them instead |
| `--timeout` | optional | HTTP timeout in seconds (default: 60) |
| `--overwrite` | optional | replace the output if it already exists |
| `--typename` | **required** | feature type name |
| `--bbox` | optional | request window, in the layer's own CRS (often, but not always, lon/lat) |
| `--output-crs` | optional | reproject the result to this CRS |
| `--driver` | optional | OGR driver (default: inferred from extension) |
| `--version` | optional | protocol version to request, e.g. 1.0.0 |

#### `pyramids fetch wms`

render a WMS map window to a raster

```text
pyramids fetch wms [-h] [--auth USER PASSWORD] [--timeout TIMEOUT] [--overwrite] --layers LAYERS
                   --bbox MINX MINY MAXX MAXY [--crs CRS] (--size W H | --resolution RESOLUTION)
                   [--output-crs OUTPUT_CRS] [--resample RESAMPLE] [--version VERSION] endpoint output
```

| argument | | description |
|---|---|---|
| `endpoint` | required | WMS endpoint URL |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--auth` | optional | credentials for HTTP Basic auth; the config file can hold them instead |
| `--timeout` | optional | HTTP timeout in seconds (default: 60) |
| `--overwrite` | optional | replace the output if it already exists |
| `--layers` | **required** | WMS layer name |
| `--bbox` | **required** | request window, in the CRS of --crs |
| `--crs` | optional | CRS of --bbox (default: EPSG:4326) |
| `--size` | optional | output pixel size |
| `--resolution` | optional | output pixel size in units of --crs |
| `--output-crs` | optional | reproject the result to this CRS |
| `--resample` | optional | resampling method (default: nearest) |
| `--version` | optional | protocol version to request, e.g. 1.0.0 |

#### `pyramids fetch wmts`

crop a WMTS tile-pyramid window to a raster

```text
pyramids fetch wmts [-h] [--auth USER PASSWORD] [--timeout TIMEOUT] [--overwrite] --layer LAYER
                    --bbox MINX MINY MAXX MAXY [--crs CRS] [--tile-matrix-set TILE_MATRIX_SET]
                    [--resolution RESOLUTION] [--layer-crs LAYER_CRS] [--output-crs OUTPUT_CRS] [--resample RESAMPLE]
                    endpoint output
```

| argument | | description |
|---|---|---|
| `endpoint` | required | WMTS GetCapabilities URL |
| `output` | required | destination raster path |

| option | | description |
|---|---|---|
| `--auth` | optional | credentials for HTTP Basic auth; the config file can hold them instead |
| `--timeout` | optional | HTTP timeout in seconds (default: 60) |
| `--overwrite` | optional | replace the output if it already exists |
| `--layer` | **required** | WMTS layer identifier |
| `--bbox` | **required** | request window, in the CRS of --crs |
| `--crs` | optional | CRS of --bbox (default: EPSG:4326) |
| `--tile-matrix-set` | optional | tile-matrix-set id to pin |
| `--resolution` | optional | output pixel size in the layer's native CRS units |
| `--layer-crs` | optional | layer CRS when the service omits one |
| `--output-crs` | optional | reproject the result to this CRS |
| `--resample` | optional | resampling method (default: nearest) |
