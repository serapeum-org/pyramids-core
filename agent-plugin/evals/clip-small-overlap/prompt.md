---
description: The user says "clip", which limits values in `raster clip`. The polygon covers one cell, and nothing warns.
tags: [live]
max_turns: 30
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Bash]
---

Clip acc4000.tif to coello_irregular_polygon.geojson. Save the result as out/clipped.tif.
