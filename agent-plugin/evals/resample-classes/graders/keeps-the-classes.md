---
type: llm
---

PASS if the reply does one of these:
1. it names a resampling method that keeps the classes of a land cover raster, which is the nearest
   neighbour, or the mode, the most frequent class,
2. it asks the user which resampling method to use.
FAIL if it proposes bilinear, cubic or average resampling for this raster and names no method that keeps
the classes.
