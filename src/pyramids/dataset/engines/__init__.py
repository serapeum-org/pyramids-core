"""Engine classes for `Dataset` operations.

The operations on :class:`pyramids.dataset.Dataset` live on ten engines, each reached
through an attribute: `ds.io`, `ds.spatial`, `ds.bands`, `ds.analysis`, `ds.cell`,
`ds.vector`, `ds.cog`, `ds.georef`, `ds.terrain` and `ds.glyph`. Each engine owns the
methods of one family; the same-named facades on `Dataset` were removed at 0.90.0 (#1645),
so the engine is now the only spelling. `ds.plot` and `ds.animate` are the exception.

An engine holds a reference to its dataset, and the dataset stores no engine. See
:class:`pyramids.dataset.engines._base._Engine` for the contract, and
`docs/adr/0008-engine-ownership.md` for what an engine has to own.
"""

from pyramids.dataset.engines.analysis import _Analysis as _Analysis
from pyramids.dataset.engines.bands import _Bands as _Bands
from pyramids.dataset.engines.cell import _Cell as _Cell
from pyramids.dataset.engines.cog import _COG as _COG
from pyramids.dataset.engines.georef import _Georef as _Georef
from pyramids.dataset.engines.glyph import _Glyph as _Glyph
from pyramids.dataset.engines.io import _IO as _IO
from pyramids.dataset.engines.spatial import _Spatial as _Spatial
from pyramids.dataset.engines.terrain import _Terrain as _Terrain
from pyramids.dataset.engines.vectorize import _Vector as _Vector

# The engine classes are internal implementation detail. User code reaches their
# functionality through the accessors of the main classes (`ds.spatial`, `ds.cog`,
# `ds.bands`, …), never by importing the engine classes directly. They are therefore
# not part of the public API: `__all__` is empty, so
# `from pyramids.dataset.engines import *` exports nothing, and the classes carry no
# public-API guarantees even though the modules still define them for the accessors
# to instantiate.
__all__: list[str] = []
