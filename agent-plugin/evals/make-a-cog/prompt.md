---
description: A conversion that loses nothing. Claude should write the file and say where it is.
tags: [live]
max_turns: 30
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Bash]
---

Make a Cloud Optimized GeoTIFF from acc4000.tif. Save it as out/acc4000_cog.tif.
