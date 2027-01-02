#!/usr/bin/env bash
# Put a small raster in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
cp "$here/../files/acc4000.tif" .
