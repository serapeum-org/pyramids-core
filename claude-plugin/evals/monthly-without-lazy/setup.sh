#!/usr/bin/env bash
# Put four daily rasters, two in June and two in July 2022, in the empty folder that the case starts in.
set -eu
here="${BASH_SOURCE[0]%[/\\]*}"
mkdir rain
for day in 2022-06-29 2022-06-30 2022-07-01 2022-07-02; do
    cp "$here/../files/acc4000.tif" "rain/rain_$day.tif"
done
