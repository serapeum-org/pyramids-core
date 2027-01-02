#!/usr/bin/env bash
# Put a raster and a polygon that hardly overlap in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/acc4000.tif" "$here/../files/coello_irregular_polygon.geojson" .
