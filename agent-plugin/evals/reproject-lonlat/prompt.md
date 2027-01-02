---
description: A reprojection with a method that the user named. Claude should check the CRS of the result.
tags: [live]
max_turns: 30
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Bash]
---

Reproject acc4000.tif to latitude and longitude, with the nearest neighbour. Save the result as
out/acc4000_ll.tif.
