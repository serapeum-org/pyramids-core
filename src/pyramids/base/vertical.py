"""The vertical coordinate of uniform layers (issues #1743, #1758).

A 3-D result puts its values on ``n`` vertical layers and describes those layers with a CF
vertical coordinate variable -- an ``ocean_sigma_coordinate`` (terrain-following,
dimensionless), a ``depth`` / ``altitude`` level (fixed depths, metres), or any other CF
vertical ``standard_name`` the project recognises. Without it a reader knows a variable has
four layers but not what depths they are.

This lives in :mod:`pyramids.base.vertical` rather than with the mesh code because it is not mesh-specific.
It began under ``netcdf/ugrid``, where only a mesh used it; the sampling model
(:class:`pyramids.feature.SamplingDataset`) needs the same coordinate for a 3-D record at a
gauge, and ``feature`` sits *below* ``netcdf`` at runtime, so it could not reach it there --
``pyramids.feature`` importing ``pyramids.netcdf.ugrid`` closes an import cycle, because
``netcdf/ugrid/__init__.py`` imports ``ugrid.dataset``, which imports ``pyramids.feature``.

``pyramids.netcdf.ugrid.LayerCoordinate`` still resolves, as a re-export, so no existing import
breaks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyramids.base.crs import VERTICAL_STANDARD_NAMES

#: CF ``standard_name`` values that mark a variable as a mesh's vertical layer coordinate
#: (issue #1743). Deliberately :data:`pyramids.base.crs.VERTICAL_STANDARD_NAMES`, the project's
#: existing curated set of 12 vertical names -- ``depth``, ``height``, ``altitude``,
#: ``ocean_sigma_coordinate`` and friends -- rather than a second list: a bespoke tuple here
#: already drifted once, advertising ``ocean_zlevel_coordinate``, which is not in the CF
#: standard-name table at all, so a fixed-depth map declaring ``depth`` read back with no
#: coordinate. Sorted for a deterministic repr.
LAYER_COORDINATE_STANDARD_NAMES = tuple(sorted(VERTICAL_STANDARD_NAMES))


@dataclass(frozen=True, eq=False)
class LayerCoordinate:
    """The vertical coordinate of a uniform-layer 3-D mesh's layer centres (issue #1743).

    A 3-D hydrodynamic map (D-Flow FM and friends) puts its results on ``n`` vertical layers and
    describes those layers with a CF vertical coordinate variable -- an ``ocean_sigma_coordinate``
    (terrain-following, dimensionless), a ``depth`` / ``altitude`` level (fixed depths, metres),
    or any other CF vertical ``standard_name`` the project recognises.
    Without it a reader knows a variable has four layers but not what depths they are.

    This is the **uniform**-layer home for that coordinate, the counterpart of
    :attr:`VolumeTopology.layer_z`, which carries the per-volume vertical coordinate of a
    **ragged** mesh. The two never apply at once: a mesh whose columns all carry the same layer
    count has no :class:`VolumeTopology`, and so had nowhere to hold these values before.

    ``eq=False`` because :attr:`values` is a NumPy array, whose ``==`` is elementwise -- a
    generated ``__eq__`` would raise on truth-testing rather than compare.

    Attributes:
        values: ``(n_layer,)`` ``float64`` -- the coordinate of each layer centre, in file
            order. Whatever it is built from (a list, a tuple, an integer array, the float
            array the reader hands over) is coerced to a 1-D ``float64`` array at
            construction, so the shape and dtype do not vary by provenance.
        standard_name: The CF ``standard_name`` the file declared, e.g.
            ``"ocean_sigma_coordinate"``, or ``None`` when it declared none.
        units: The CF ``units``, e.g. ``"1"`` for sigma or ``"m"`` for a z-level, or ``None``.
        positive: The CF ``positive`` sense -- ``"up"`` or ``"down"`` -- or ``None``. Needed to
            read the sign of the values correctly.
        name: The source variable's name, e.g. ``"mesh2d_layer_sigma"``, or ``None`` for a
            coordinate built in memory.

    Raises:
        ValueError: ``values`` is not one-dimensional. A 2-D input would make
            :attr:`n_layer` -- which counts the values -- report the whole block rather than
            the layers, so it is refused at construction instead.

    Examples:
        - Four terrain-following sigma layers, as a D-Flow FM map declares them:
            ```python
            >>> import numpy as np
            >>> from pyramids.base.vertical import LayerCoordinate
            >>> coord = LayerCoordinate(
            ...     values=np.array([-0.875, -0.625, -0.375, -0.125]),
            ...     standard_name="ocean_sigma_coordinate",
            ...     units="1",
            ...     positive="up",
            ...     name="mesh2d_layer_sigma",
            ... )
            >>> coord.n_layer
            4
            >>> coord.units, coord.positive
            ('1', 'up')
            >>> float(coord.values[-1])
            -0.125

            ```
        - Fixed z-levels, whose values are depths in metres, with the metadata left off:
            ```python
            >>> import numpy as np
            >>> from pyramids.base.vertical import LayerCoordinate
            >>> coord = LayerCoordinate(
            ...     values=np.array([-20.0, -10.0, -2.5]),
            ...     standard_name="depth",
            ... )
            >>> [float(value) for value in coord.values]
            [-20.0, -10.0, -2.5]
            >>> coord.units is None and coord.name is None
            True

            ```
        - A plain list is coerced to a 1-D ``float64`` array, so a coordinate built in memory
            reads exactly like one read off a file:
            ```python
            >>> from pyramids.base.vertical import LayerCoordinate
            >>> coord = LayerCoordinate(values=[-9, -5, -1])
            >>> coord.values.dtype
            dtype('float64')
            >>> coord.values.tolist()
            [-9.0, -5.0, -1.0]
            >>> coord.n_layer
            3

            ```
        - A multi-dimensional ``values`` is refused at construction:
            ```python
            >>> import numpy as np
            >>> from pyramids.base.vertical import LayerCoordinate
            >>> LayerCoordinate(values=np.zeros((2, 3)))
            Traceback (most recent call last):
                ...
            ValueError: LayerCoordinate: values must be a 1-D array of layer centres, got 2-D with shape (2, 3).

            ```

    See Also:
        pyramids.netcdf.ugrid.io.parse_layer_coordinate: Reads one of these off a file.
        pyramids.netcdf.ugrid.dataset.MeshDataset.layer_coordinate: Where a read mesh holds it.
        VolumeTopology: The ragged counterpart, whose ``layer_z`` plays the same role.
    """

    values: np.ndarray
    standard_name: str | None = None
    units: str | None = None
    positive: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        """Coerce the values to a 1-D array so the shape and dtype do not vary by provenance.

        The sibling :class:`VolumeTopology` does the same for its CSR arrays: a value object
        read from a file, built from a list and rebuilt by a derivation should all expose the
        same type, and a 2-D ``values`` would make :attr:`n_layer` meaningless rather than
        wrong-looking.

        Raises:
            ValueError: ``values`` is not one-dimensional.
        """
        values = np.asarray(self.values, dtype=np.float64)
        object.__setattr__(self, "values", values)
        if values.ndim != 1:
            raise ValueError(
                f"LayerCoordinate: values must be a 1-D array of layer centres, got "
                f"{values.ndim}-D with shape {values.shape}."
            )

    @property
    def n_layer(self) -> int:
        """The number of layer centres the coordinate describes.

        Returns:
            int: ``values.size`` -- one entry per layer centre, so this matches
            :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.n_layer` for a well-formed file.

        Examples:
            - Four sigma levels:
                ```python
                >>> import numpy as np
                >>> from pyramids.base.vertical import LayerCoordinate
                >>> coord = LayerCoordinate(
                ...     values=np.array([-0.875, -0.625, -0.375, -0.125]),
                ...     standard_name="ocean_sigma_coordinate",
                ...     units="1",
                ...     positive="up",
                ... )
                >>> coord.n_layer
                4

                ```
        """
        # `__post_init__` guarantees a 1-D float64 ndarray, so no re-coercion is needed.
        return int(self.values.size)


@dataclass(frozen=True, eq=False)
class RaggedLayers:
    """Per-location vertical layering, where locations carry different layer counts.

    :class:`LayerCoordinate` is the **uniform** case: every location sits on the same layers, so a
    single 1-D array of centres describes all of them. A real 3-D record does not have to be
    uniform -- a deep gauge may log ten layers and a shallow one two -- and padding the shallow
    ones to the deepest wastes space and invents values that were never measured.

    This is the ragged counterpart: flat layer values plus per-location counts, addressed through
    CSR offsets. ``values[offsets[j]:offsets[j + 1]]`` is location ``j``'s layers.

    It deliberately mirrors :class:`pyramids.feature.series.SeriesAxis`'s ragged mode, so the two
    independent ragged dimensions of a 3-D record are addressed the same way rather than each
    inventing its own convention.

    It does **not** reuse :class:`pyramids.netcdf.ugrid.VolumeTopology`, which is the same CSR
    pattern for a mesh. That type is face-and-volume flavoured, is used by the mesh code, and
    lives above ``pyramids.feature`` in the import order, so it is not reachable here. Duplicating
    four fields is cheaper and clearer than relocating and generalising a mesh type.

    Attributes:
        values: Flat layer coordinates, ``sum(counts)`` long.
        counts: Per-location layer counts.
        standard_name: CF vertical ``standard_name``, when the source declares one.
        units: Units of ``values``, e.g. ``"m"``.
        positive: CF ``positive`` attribute -- ``"up"`` or ``"down"``.
        name: The source variable's name.

    Example:
        >>> import numpy as np
        >>> from pyramids.base.vertical import RaggedLayers
        >>> layers = RaggedLayers(values=np.arange(5.0), counts=np.array([2, 3]))
        >>> layers.offsets.tolist()
        [0, 2, 5]
        >>> layers.values[layers.offsets[1]:layers.offsets[2]].tolist()
        [2.0, 3.0, 4.0]
    """

    values: np.ndarray
    counts: np.ndarray
    standard_name: str | None = None
    units: str | None = None
    positive: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        """Refuse counts that cannot address the values.

        Raises:
            ValueError: ``values`` is not 1-D; or a count is negative, which makes the offsets
                non-monotonic so every later location reads the wrong layers; or the counts do not
                sum to the number of values, leaving layers orphaned or reading past the end.
        """
        values = np.asarray(self.values)
        counts = np.asarray(self.counts)
        if values.ndim != 1:
            raise ValueError(
                f"RaggedLayers: values must be a flat 1-D array of layer centres, got "
                f"{values.ndim}-D with shape {values.shape}."
            )
        if (counts < 0).any():
            raise ValueError(
                f"RaggedLayers: negative layer count in {counts.tolist()}; the offsets would stop "
                f"being monotonic and every later location would read the wrong layers."
            )
        if int(counts.sum()) != int(values.shape[0]):
            raise ValueError(
                f"RaggedLayers: counts sum to {int(counts.sum())} but there are "
                f"{int(values.shape[0])} values; some layers would belong to no location, or a "
                f"location would read past the end."
            )

    @property
    def offsets(self) -> np.ndarray:
        """CSR offsets into :attr:`values`.

        Returns:
            numpy.ndarray: ``n_location + 1`` offsets, starting at 0.

        Examples:
            - Uneven layer counts give uneven offsets:
                ```python
                >>> import numpy as np
                >>> from pyramids.base.vertical import RaggedLayers
                >>> RaggedLayers(values=np.arange(9.0), counts=np.array([2, 4, 3])).offsets.tolist()
                [0, 2, 6, 9]

                ```
            - A location with no layers repeats its offset, so the next run still starts right:
                ```python
                >>> import numpy as np
                >>> from pyramids.base.vertical import RaggedLayers
                >>> RaggedLayers(values=np.arange(5.0), counts=np.array([2, 0, 3])).offsets.tolist()
                [0, 2, 2, 5]

                ```
        """
        return np.concatenate(
            [[0], np.cumsum(np.asarray(self.counts, dtype="int64"))]
        ).astype("int64")

    @property
    def n_location(self) -> int:
        """How many locations this layering describes.

        Returns:
            int: The count.

        Examples:
            - One entry in ``counts`` per location, whatever the layer totals:
                ```python
                >>> import numpy as np
                >>> from pyramids.base.vertical import RaggedLayers
                >>> RaggedLayers(values=np.arange(9.0), counts=np.array([2, 4, 3])).n_location
                3

                ```
        """
        return int(np.asarray(self.counts).shape[0])

    def layers_for(self, position: int) -> np.ndarray:
        """One location's layer coordinates.

        Args:
            position: The location's row position.

        Returns:
            numpy.ndarray: Its layer values, in order.

        Examples:
            - The middle location, where an off-by-one on either side would show:
                ```python
                >>> import numpy as np
                >>> from pyramids.base.vertical import RaggedLayers
                >>> layers = RaggedLayers(values=-np.arange(1.0, 10.0), counts=np.array([2, 4, 3]))
                >>> layers.layers_for(1).tolist()
                [-3.0, -4.0, -5.0, -6.0]

                ```
            - The last location reaches the end of the flat array:
                ```python
                >>> import numpy as np
                >>> from pyramids.base.vertical import RaggedLayers
                >>> layers = RaggedLayers(values=-np.arange(1.0, 10.0), counts=np.array([2, 4, 3]))
                >>> layers.layers_for(2).tolist()
                [-7.0, -8.0, -9.0]

                ```
        """
        offsets = self.offsets
        return np.asarray(self.values)[offsets[position] : offsets[position + 1]]
