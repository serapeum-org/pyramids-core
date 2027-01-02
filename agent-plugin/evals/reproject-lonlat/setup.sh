#!/usr/bin/env bash
# Put a small raster in UTM zone 18N in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/acc4000.tif" .
