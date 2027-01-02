#!/usr/bin/env bash
# Put a raster and four polygons, two of them very small, in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/acc4000.tif" "$here/../files/coello_polygons.geojson" .
