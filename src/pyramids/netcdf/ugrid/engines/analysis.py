"""Analysis engine for :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` (`mesh.analysis`).

Owns the per-element analysis family -- the cell-wise transforms (`apply` / `combine` / `calc` /
`astype` / `round` / `clip` / `fillna` / `fill_domain` / `where` / `isin` /
`isnull` / `notnull`), the rescalers (`normalize` / `percentile_stretch` /
`match_histogram`), the
value comparisons (`equals` / `identical`), the focal (neighbourhood) aggregations
(`focal_mean` / `focal_std` / `focal_apply`), the morphology / coverage helpers (`sieve` /
`proximity` / `footprint`), the spatial fillers (`fill_na_spatial` / `laplace_interpolate`),
the sampling / extraction family (`sample` / `sample_line` / `sample_random` / `extract` /
`zonal_stats`), the domain descriptors (`get_histogram` / `domain_area` /
`count_domain_cells` / `masked_values`) and the whole-axis time reductions
(`max` / `min` / `mean` / `std` / `sum` / `var`). It mirrors the raster `Dataset`
analysis surface. The spatial clip this engine used to carry was removed at 0.90.0 and its polygon
path lives on `mesh.spatial.crop`; `clip` here is the value clamp (#1687).

Most methods carry their body here, pulling what they need from the mesh-local kernels
(:mod:`~pyramids.netcdf.ugrid.analysis`, :mod:`~pyramids.netcdf.ugrid.focal`,
:mod:`~pyramids.netcdf.ugrid.fill`, :mod:`~pyramids.netcdf.ugrid.graph`,
:mod:`~pyramids.netcdf.ugrid.vector_ops`, :mod:`~pyramids.netcdf.ugrid.spatial`) and the shared
:mod:`pyramids.base._array_ops` / :mod:`pyramids.base._reductions`, none of which imports
`ugrid.dataset`. `masked_values` still has its body on :class:`MeshDataset`, as
`_masked_values_impl`, and is delegated to. The six reductions forward to the already-migrated
`mesh.selection.reduce` engine, so they do not re-emit the selection family's deprecation warning.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pandas import DataFrame

from pyramids.base import _array_ops
from pyramids.base._array_ops import array_equals, array_identical
from pyramids.base._deprecation import renamed_arguments
from pyramids.base._errors import CRSError, NoDataCollisionWarning
from pyramids.base._reductions import gaps_as_nan, reduce_by_label
from pyramids.base.geodesy import _area_scale, geodesic_geometry_area
from pyramids.dataset._calc import eval_calc
from pyramids.netcdf.ugrid import analysis as _analysis
from pyramids.netcdf.ugrid import fill as _fill
from pyramids.netcdf.ugrid import focal as _focal
from pyramids.netcdf.ugrid import graph as _graph
from pyramids.netcdf.ugrid import vector_ops as _vector_ops
from pyramids.netcdf.ugrid._facades import _KEEP, _MeshFacades, _representable
from pyramids.netcdf.ugrid.engines._base import _MeshEngine, logger
from pyramids.netcdf.ugrid.spatial import MeshSpatialIndex, subset_mesh_by_faces

if TYPE_CHECKING:
    from pyramids.feature import FeatureCollection
    from pyramids.feature.series import SamplingDataset
    from pyramids.netcdf.ugrid.dataset import MeshDataset
    from pyramids.netcdf.ugrid.models import MeshVariable


class _MeshAnalysis(_MeshEngine):
    """Per-element analysis ops for a mesh (``mesh.analysis``)."""

    __slots__ = ()

    def apply(self, func: Any, variable_name: str | None = None) -> MeshDataset:
        """Apply ``func`` to every element of a variable (issue #1375).

        The mesh counterpart of the raster ``apply``. ``func`` receives the whole array, so a
        numpy ufunc runs vectorised rather than once per element. The shape must survive, since
        the result still has to line up with the mesh elements it describes.

        Args:
            func: A callable taking and returning an array of the same shape.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset carrying the transformed values.

        Raises:
            ValueError: ``func`` changed the array shape.

        See Also:
            astype: Cast values to another dtype.
            round: Round values to a number of decimal places.
        """
        var = self._ds._facade_variable("apply", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        result, declared = _array_ops.apply_values(
            values, func, domain=domain, sentinel=var.nodata
        )
        return self._ds._rewrap(var, result, nodata=declared)

    def combine(
        self,
        other: MeshDataset,
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        variable_name: str | None = None,
        no_data_value: Any = np.nan,
    ) -> MeshDataset:
        """Combine one variable of two meshes element by element, a gap in either staying a gap.

        The binary counterpart of :meth:`apply`, and the mesh form of the raster `combine`: the
        difference of two runs, a ratio, a per-element maximum. Subtracting the arrays directly
        reads the no-data sentinel as a value, so a face that is dry in one run comes out as a
        depth of `-1002.0`.

        Both meshes must already share a topology; nothing is regridded. The time steps are
        matched by position, and the result keeps this mesh's stamps, attributes and wet/dry
        mask.

        Args:
            other: The second operand, on the same mesh topology.
            func: A callable taking the two operands' values as flat arrays and returning one
                array of the same length. It sees only the elements that hold data in both.
            variable_name: The variable to combine, named alike in both meshes (default: the
                only one).
            no_data_value: What marks a gap in the result. `NaN` (the default) makes the result
                floating point. A number is written into the gaps and declared, and keeps a
                whole-number result whole when its type can hold it. `None` declares no gap and
                hands every element to `func`, gaps included.

        Returns:
            MeshDataset: This mesh with the variable replaced by the combined values.

        Warns:
            NoDataCollisionWarning: `no_data_value` is also a value `func` computed, so those
                elements read back as gaps.

        Raises:
            TypeError: `other` is not a mesh, or `func` is not callable.
            AlignmentError: The meshes do not share a topology.
            KeyError: Either mesh has no variable of that name.
            ValueError: The variable has another shape or mesh location in `other`, or `func`
                returned a different number of values than it was given.

        Examples:
            - The change between two runs, where the second face is dry in the first:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> def run(depth):
                ...     mesh = MeshDataset.from_arrays(
                ...         node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...         node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...         face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...         data={"depth": np.array(depth)},
                ...     )
                ...     mesh["depth"].nodata = -999.0
                ...     return mesh
                >>> change = run([5.0, -999.0]).analysis.combine(run([2.0, 3.0]), np.subtract)
                >>> change["depth"].data.tolist()
                [3.0, nan]

                ```

        See Also:
            apply: A function of one variable.
            broadcast_equals: Whether two meshes hold the same values.
        """
        self._require_mesh_operand("combine", other)
        if not callable(func):
            raise TypeError(
                f"combine: func must be callable, got {type(func).__name__}."
            )
        mine = self._ds._facade_variable("combine", variable_name)
        theirs = self._matching_variable("combine", mine, other)
        left, right = np.asarray(mine.data), np.asarray(theirs.data)
        domain = _array_ops.notnull(left, mine.nodata) & _array_ops.notnull(
            right, theirs.nodata
        )
        if no_data_value is None:
            domain = np.ones(left.shape, dtype=bool)
        values = np.asarray(func(left[domain], right[domain]))
        if values.shape != (int(domain.sum()),):
            raise ValueError(
                f"combine: func returned an array of shape {values.shape} for "
                f"{int(domain.sum())} elements; it must return one value per element."
            )
        if no_data_value is None:
            result = values.reshape(left.shape)
        else:
            whole = values.dtype.kind in "iu" and _array_ops.holds(
                values.dtype, no_data_value
            )
            dtype = values.dtype if whole else np.result_type(values.dtype, np.float32)
            result = np.full(left.shape, no_data_value, dtype=dtype)
            if (values == no_data_value).any():
                warnings.warn(
                    f"combine: no_data_value={no_data_value!r} is also a value the function "
                    "computed, so those elements read back as gaps. Pass one it cannot reach.",
                    NoDataCollisionWarning,
                    stacklevel=2,
                )
            result[domain] = values
        return cast("MeshDataset", self._ds._rewrap(mine, result, nodata=no_data_value))

    @staticmethod
    def _require_mesh_operand(operation: str, other: Any) -> None:
        """Refuse a second operand that is not a mesh.

        Args:
            operation: The calling method's name, for the message.
            other: The operand to check.

        Raises:
            TypeError: `other` is not a `MeshDataset`.
        """
        if not isinstance(other, _MeshFacades):
            raise TypeError(
                f"{operation}: expected another MeshDataset, got {type(other).__name__}."
            )

    def _matching_variable(self, operation: str, mine: Any, other: MeshDataset) -> Any:
        """The variable of `other` that lines up element for element with `mine`.

        Args:
            operation: The calling method's name, for the messages.
            mine: This mesh's variable.
            other: The mesh to read its namesake from.

        Returns:
            MeshVariable: `other`'s variable of the same name, shape and location.

        Raises:
            AlignmentError: The meshes do not share a topology.
            KeyError: `other` has no variable of that name.
            ValueError: The variable has another shape or mesh location in `other`.
        """
        self._ds._assert_same_topology(other, operation)
        theirs = other._facade_variable(operation, mine.name)
        shape, other_shape = np.shape(mine.data), np.shape(theirs.data)
        if shape != other_shape or mine.location != theirs.location:
            raise ValueError(
                f"{operation}: variable {mine.name!r} is {shape} on the {mine.location}s "
                f"here and {other_shape} on the {theirs.location}s in the other mesh."
            )
        return theirs

    def calc(
        self,
        expr: str,
        *others: MeshDataset,
        variable_name: str | None = None,
        dtype: str | None = None,
    ) -> MeshDataset:
        """Evaluate a string expression over one variable of this mesh and of others.

        The mesh form of the raster `calc`: this mesh is bound to `A` and each mesh in `others`
        to `B`, `C`, ... The expression runs through the same whitelist, never `eval`, so only
        arithmetic, single comparisons and a few `np.<func>` calls (`where`, `clip`, `log`,
        `log10`, `exp`, `sqrt`, `abs`, `minimum`, `maximum`, `power`) are allowed.

        An element that is a gap in any operand is a gap in the result, as in :meth:`combine`.
        The raster `calc` differs: there the no-data value takes part in the arithmetic.

        Args:
            expr: The expression, e.g. `"(A - B) / B"`.
            *others: More meshes on the same topology, at most 25.
            variable_name: The variable to read, named alike in every mesh (default: the only
                one).
            dtype: Cast the result to this type. An integer type is refused while the result
                has gaps, since it could not mark them. That includes the ones the expression
                makes, by dividing by zero for example.

        Returns:
            MeshDataset: This mesh with the variable replaced by the result, as floating point
            with `NaN` for the gaps unless `dtype` says otherwise. A comparison gives `0.0` and
            `1.0`.

        Raises:
            TypeError: An operand is not a mesh.
            AlignmentError: The meshes do not share a topology.
            KeyError: A mesh has no variable of that name.
            ValueError: There are more than 26 inputs, the expression uses something it may not,
                the variable has another shape or location in one of the meshes, or `dtype` is
                an integer type and the result has gaps.
            SyntaxError: `expr` is not a valid expression.

        Examples:
            - The relative change between two runs:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> def run(depth):
                ...     return MeshDataset.from_arrays(
                ...         node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...         node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...         face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...         data={"depth": np.array(depth)},
                ...     )
                >>> change = run([3.0, np.nan]).analysis.calc("(A - B) / B", run([2.0, 1.0]))
                >>> change["depth"].data.tolist()
                [0.5, nan]

                ```

        See Also:
            combine: A Python function of two meshes instead of an expression.
            apply: A function of one variable.
        """
        for other in others:
            self._require_mesh_operand("calc", other)
        if len(others) > 25:
            raise ValueError("calc supports at most 26 input meshes (bound A..Z).")
        mine = self._ds._facade_variable("calc", variable_name)
        operands = [
            mine,
            *(self._matching_variable("calc", mine, other) for other in others),
        ]
        arrays = [np.asarray(operand.data) for operand in operands]
        domain = np.ones(arrays[0].shape, dtype=bool)
        for operand, array in zip(operands, arrays):
            domain &= _array_ops.notnull(array, operand.nodata)
        # Only the elements every operand holds are handed over, so a sentinel is never
        # multiplied as if it were a measurement.
        values = np.asarray(
            eval_calc(
                expr,
                {chr(ord("A") + i): array[domain] for i, array in enumerate(arrays)},
            )
        )
        result = np.full(
            domain.shape, np.nan, dtype=np.result_type(values.dtype, np.float32)
        )
        # A scalar expression such as `"1"` broadcasts over the domain here.
        result[domain] = values
        declared: Any = np.nan
        if dtype is not None:
            # Read off the values computed, not the inputs: `A / A` makes a gap of a zero.
            floating = np.dtype(dtype).kind == "f"
            held = ~np.isnan(result) if floating else np.isfinite(result)
            if np.dtype(dtype).kind in "iu" and not held.all():
                raise ValueError(
                    f"calc: the result has gaps, which {np.dtype(dtype).name} cannot mark. "
                    "Leave `dtype` out and use `analysis.astype(dtype, no_data_value=...)` "
                    "on the result."
                )
            result, declared = _array_ops.astype_values(
                result,
                dtype,
                domain=held,
                sentinel=np.nan if floating else None,
                operation="calc",
            )
        return cast("MeshDataset", self._ds._rewrap(mine, result, nodata=declared))

    def fill_domain(
        self, value: float, variable_name: str | None = None
    ) -> MeshDataset:
        """Set every element that holds data to one value; a gap stays a gap.

        The opposite of :meth:`fillna`, which writes to the gaps.

        Args:
            value: The value to write. An integer variable widens to float when it cannot hold
                it.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with the domain filled.

        Examples:
            - Mark the faces that have a value:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([5.0, np.nan])},
                ... )
                >>> mesh.analysis.fill_domain(1.0)["depth"].data.tolist()
                [1.0, nan]

                ```

        See Also:
            fillna: Write to the gaps instead.
        """
        var = self._ds._facade_variable("fill_domain", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        filled = values.astype(_array_ops.fill_dtype(values.dtype, value), copy=True)
        filled[domain] = value
        return self._ds._rewrap(var, filled)

    def normalize(self, variable_name: str | None = None) -> np.typing.NDArray:
        """Rescale a variable into `0.0`-`1.0` over its own range, leaving the gaps out.

        Like the raster `normalize`, this answers the array rather than a dataset. A temporal
        variable is rescaled over every step at once, so the steps stay comparable.

        Args:
            variable_name: Variable to act on (default: the only one).

        Returns:
            np.ndarray: The rescaled values, `NaN` in the gaps, and `0.0` throughout for a
            constant variable.

        Examples:
            - Three values and a gap:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"z": np.array([1.0, 2.0, 3.0, np.nan])},
                ...     data_locations={"z": "node"},
                ... )
                >>> mesh.analysis.normalize().tolist()
                [0.0, 0.5, 1.0, nan]

                ```

        See Also:
            percentile_stretch: Rescale between two percentiles, so outliers do not set the
                range.
        """
        var = self._ds._facade_variable("normalize", variable_name)
        return _array_ops.normalize_values(
            gaps_as_nan(np.asarray(var.data), var.nodata)
        )

    def percentile_stretch(
        self,
        lower: float = 2.0,
        upper: float = 98.0,
        *,
        variable_name: str | None = None,
    ) -> MeshDataset:
        """Rescale so two percentiles become `0` and `1`, clipping everything outside them.

        Args:
            lower: The percentile that becomes `0`. Defaults to 2.
            upper: The percentile that becomes `1`. Defaults to 98.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with the stretched values, `NaN` in the gaps.

        Raises:
            ValueError: The percentiles do not satisfy `0 <= lower < upper <= 100`, the variable
                holds no data, or both percentiles fall on the same value.

        Examples:
            - The lower half of the values fills the whole range:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"z": np.array([1.0, 2.0, 3.0, np.nan])},
                ...     data_locations={"z": "node"},
                ... )
                >>> mesh.analysis.percentile_stretch(0, 50)["z"].data.tolist()
                [0.0, 1.0, 1.0, nan]

                ```

        See Also:
            normalize: Rescale over the full range.
            match_histogram: Rescale onto another variable's distribution.
        """
        var = self._ds._facade_variable("percentile_stretch", variable_name)
        values = gaps_as_nan(np.asarray(var.data), var.nodata)
        stretched = _array_ops.stretch_values(values, np.isfinite(values), lower, upper)
        return self._ds._rewrap(var, stretched, nodata=np.nan)

    def match_histogram(
        self,
        reference: MeshDataset,
        *,
        variable_name: str | None = None,
        reference_variable: str | None = None,
        bins: int = 256,
    ) -> MeshDataset:
        """Remap a variable so its distribution matches a reference's.

        Only the values are compared, so the two meshes need not share a topology.

        Args:
            reference: The mesh whose distribution is matched.
            variable_name: Variable to remap (default: the only one).
            reference_variable: Variable of `reference` to match (default: the one named like
                the variable being remapped).
            bins: How many quantile levels sample each distribution. Defaults to 256.

        Returns:
            MeshDataset: A new dataset with the remapped values, `NaN` in the gaps.

        Raises:
            TypeError: `reference` is not a mesh.
            KeyError: Either mesh has no variable of the name asked for.
            ValueError: `bins` is less than 1, either variable holds no data, or the variable
                being remapped holds a single value throughout.

        Examples:
            - Three values spread over a wider reference:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> def field(values):
                ...     return MeshDataset.from_arrays(
                ...         node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...         node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...         face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...         data={"z": np.array(values)},
                ...         data_locations={"z": "node"},
                ...     )
                >>> matched = field([1.0, 2.0, 3.0, np.nan]).analysis.match_histogram(
                ...     field([10.0, 20.0, 30.0, 40.0])
                ... )
                >>> matched["z"].data.tolist()
                [10.0, 25.0, 40.0, nan]

                ```

        See Also:
            percentile_stretch: Rescale between two percentiles of the variable itself.
        """
        self._require_mesh_operand("match_histogram", reference)
        var = self._ds._facade_variable("match_histogram", variable_name)
        other = reference._facade_variable(
            "match_histogram",
            var.name if reference_variable is None else reference_variable,
        )
        values = gaps_as_nan(np.asarray(var.data), var.nodata)
        target = gaps_as_nan(np.asarray(other.data), other.nodata)
        matched = _array_ops.match_values(
            values, np.isfinite(values), target, np.isfinite(target), bins
        )
        return self._ds._rewrap(var, matched, nodata=np.nan)

    def data_extent(self, variable_name: str | None = None) -> np.typing.NDArray | None:
        """Bounding box of the faces a variable holds data on.

        `total_bounds` is the box of the whole mesh; this is the box of its :meth:`footprint`.
        As there, a dry face still counts: it holds a value.

        Args:
            variable_name: Face variable to act on (default: the only one).

        Returns:
            np.ndarray | None: `[minx, miny, maxx, maxy]`, or `None` when no face holds data.

        Raises:
            ValueError: The variable is not one value per face (select a step first).

        Examples:
            - Data on the left square only:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, np.nan])},
                ... )
                >>> mesh.analysis.data_extent().tolist()
                [0.0, 0.0, 1.0, 1.0]

                ```

        See Also:
            footprint: The outline itself rather than its box.
        """
        # Reads the nodes of the faces that hold data; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("data_extent")
        var = self._ds._facade_variable("data_extent", variable_name)
        values = np.asarray(var.data)
        if var.location != "face" or values.shape != (mesh.n_face,):
            raise ValueError(
                f"data_extent: expected one value per face -- a 1-D array of {mesh.n_face}, "
                f"got shape {values.shape} on the {var.location}s. Select a single step "
                "first, e.g. with isel(time=...)."
            )
        faces = mesh.face_node_connectivity.as_masked()[
            _array_ops.notnull(values, var.nodata)
        ]
        nodes = np.ma.compressed(faces)
        extent = None
        if nodes.size:
            x, y = mesh.node_x[nodes], mesh.node_y[nodes]
            extent = np.array([x.min(), y.min(), x.max(), y.max()], dtype="float64")
        return extent

    def astype(
        self,
        dtype: Any,
        variable_name: str | None = None,
        *,
        no_data_value: Any = _array_ops.KEEP_NO_DATA,
    ) -> MeshDataset:
        """Cast variable values to a different dtype.

        Args:
            dtype: Target numpy dtype.
            variable_name: Variable to act on (default: the only one).
            no_data_value: What marks a gap in the result. Left out, the variable's own no-data
                value is kept. A number replaces it, which a cast to a type that cannot hold
                the old one needs. `None` declares no gap.

        Returns:
            MeshDataset: A new dataset with the new dtype.

        Examples:
            - A type that cannot hold the old gap marker needs a new one:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, np.nan])},
                ...     epsg=32631,
                ... )
                >>> whole = mesh.analysis.astype("uint8", no_data_value=255)
                >>> whole["depth"].data.tolist(), whole["depth"].nodata
                ([5, 255], 255.0)

                ```

        See Also:
            round: Round floating-point values before an integer cast.

        """
        var = self._ds._facade_variable("astype", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        result, declared = _array_ops.astype_values(
            values,
            dtype,
            domain=domain,
            sentinel=var.nodata,
            no_data_value=no_data_value,
            operation="astype",
        )
        return self._ds._rewrap(var, result, nodata=declared)

    def clip(
        self,
        min: Any = None,
        max: Any = None,
        variable_name: str | None = None,
        bound_names: tuple[str, str] = ("min", "max"),
    ) -> MeshDataset:
        """Bound variable values to `[min, max]`; a gap stays a gap.

        The gaps are left out of the clamping and re-marked afterwards, so a `-9999.0`
        gap is not lifted to the lower bound and turned into a measurement.

        `clip` clamps values and `crop` subsets geometry, the same way round here as on
        `Dataset` and `NetCDF`. The clamp was once spelled `clip_values` because the mesh
        carried a *spatial* `clip`; that one was deprecated by #1723 and removed at 0.90.0,
        which freed the name (#1687).

        Args:
            min: The lower bound, or `None` for none. Named as xarray names it, matching
                `pyramids.dataset.engines.analysis._Analysis.clip`.
            max: The upper bound, or `None` for none.
            variable_name: Variable to act on (default: the only one).
            bound_names: The `(lower, upper)` names the bounds are given in the error messages,
                defaulting to `("min", "max")`; a CLI caller passes `("--lower", "--upper")`.

        Returns:
            MeshDataset: A new dataset with clamped values.

        Raises:
            ValueError: Neither bound is given, `min` is above `max` -- numpy would quietly
                set every cell to `max` there -- or a bound is NaN, which compares false
                against everything and would leave every cell NaN and unflagged.
            TypeError: A bound is not a real number. This is also what a pre-0.90.0
                `clip(polygon)` gets, so the spatial call fails loudly rather than reading
                the geometry as `min`.
                Also raised when this dataset holds several data variables and
                `variable_name` names none of them, so there is no single array to clamp.
            KeyError: `variable_name` is not a data variable of this dataset.

        See Also:
            round: Round values to a number of decimal places.
            pyramids.netcdf.ugrid.engines.spatial._MeshSpatial.crop: Subset the geometry.

        Examples:
            - Clamp a two-face field into `[12, 18]`:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 4.0, 4.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 2.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"v": np.array([10.0, 20.0])},
                ...     data_locations={"v": "face"},
                ... )
                >>> np.asarray(mesh.analysis.clip(12.0, 18.0)["v"].data).tolist()
                [12.0, 18.0]

                ```
            - One-sided: bound from below only, leaving the upper end alone:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 4.0, 4.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 2.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"v": np.array([10.0, 20.0])},
                ...     data_locations={"v": "face"},
                ... )
                >>> np.asarray(mesh.analysis.clip(min=15.0)["v"].data).tolist()
                [15.0, 20.0]

                ```

        """
        var = self._ds._facade_variable("clip", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        result, declared = _array_ops.clip_values(
            values,
            min,
            max,
            domain=domain,
            sentinel=var.nodata,
            operation="clip",
            bound_names=bound_names,
        )
        return self._ds._rewrap(var, result, nodata=declared)

    def clip_values(
        self, lower: Any = None, upper: Any = None, variable_name: str | None = None
    ) -> MeshDataset:
        """Deprecated alias of `clip`, removed in 0.100.0.

        Args:
            lower: The lower bound; `clip`'s `min`.
            upper: The upper bound; `clip`'s `max`.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: Whatever `clip` returns for the same bounds.

        """
        warnings.warn(
            "`clip_values` is deprecated and will be removed in 0.100.0; use "
            "`clip(min=..., max=...)`, which clamps values on every class now that the "
            "mesh spatial `clip` is gone (#1687).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.clip(min=lower, max=upper, variable_name=variable_name)

    def round(self, decimals: int = 0, variable_name: str | None = None) -> MeshDataset:
        """Round variable values to *decimals* decimal places.

        Args:
            decimals: Number of decimal places.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with rounded values.

        See Also:
            clip: Clamp values to a range.

        """
        var = self._ds._facade_variable("round", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        result, declared = _array_ops.round_values(
            values, decimals, domain=domain, sentinel=var.nodata, operation="round"
        )
        return self._ds._rewrap(var, result, nodata=declared)

    def fillna(self, value: Any, variable_name: str | None = None) -> MeshDataset:
        """Replace missing values with *value*.

        Args:
            value: The fill value.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with missing values replaced.

        See Also:
            isnull: Boolean mask of missing positions.
            fill_na_spatial: Fill gaps from the nearest valid spatial
                element.

        """
        var = self._ds._facade_variable("fillna", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        result, declared = _array_ops.fillna(
            values, value, domain=domain, sentinel=var.nodata
        )
        return self._ds._rewrap(var, result, nodata=declared)

    def fill_na_spatial(
        self, variable_name: str | None = None, *, max_distance: float | None = None
    ) -> MeshDataset:
        """Fill each gap from the nearest valid element in space.

        Where :meth:`interpolate_na` fills along time, this fills across the mesh: a gap takes
        the value of the closest element that has one.

        Args:
            variable_name: The variable to fill, or ``None`` for the only one.
            max_distance: Leave a gap unfilled when no valid element is this close. ``None``
                (the default) is unbounded.

        Returns:
            MeshDataset: A new dataset with the gaps filled.
        """
        # The spatial fill is built around the 2D mesh (face centroids / edge coordinates in
        # `_location_coords`); 1D node-graph filling is a follow-up to #1652, so refuse a 1D
        # mesh cleanly for now rather than lean on a path only part of the kernel supports.
        mesh = self._ds._require_mesh2d("fill_na_spatial")
        var = self._ds._facade_variable("fill_na_spatial", variable_name)
        filled = _fill.fill_na_spatial(
            mesh,
            self._ds._gap_free(var),
            var.location,
            max_distance=max_distance,
        )
        return self._ds._rewrap(var, filled)

    def where(
        self,
        cond: Any,
        other: Any = np.nan,
        variable_name: str | None = None,
        *,
        drop: bool = False,
    ) -> MeshDataset:
        """Keep the elements ``cond`` selects and mask the rest (issue #1375).

        The mesh counterpart of the raster ``where``. A ``nodata`` / NaN element is never
        selected — there is no value there to keep — so it goes to ``other`` whatever ``cond``
        says, leaving the result with one masking convention rather than two.

        The per-timestep active mask (:attr:`~pyramids.netcdf.ugrid.models.MeshVariable.active`)
        is **not** applied here. Keeping "dry" distinct from "missing" is the whole point of
        that field (issue #1331), so activity-aware masking is something a caller composes
        explicitly: ``ds.where(ds.active_mask(name) & (values > 0))``.

        Args:
            cond: A boolean array broadcastable to the variable's values.
            other: What an unselected element holds. Defaults to NaN.
            variable_name: Variable to act on (default: the only one).
            drop: Trim the mesh to the faces `cond` selected in at least one step, and a
                condition with a time axis to the steps it selected a face in. Read off the
                condition, so a selected gap keeps its face. Every variable is trimmed alike.

        Returns:
            MeshDataset: A new dataset with the unselected elements masked, trimmed when
            `drop` is set.

        Raises:
            ValueError: `cond` does not broadcast onto the values; or `drop` is set and
                the variable is not on the faces, or `cond` selects nothing.

        Examples:
            - Keep the deep face, then trim the mesh to it:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, 0.2])},
                ...     epsg=32631,
                ... )
                >>> mesh.analysis.where(mesh["depth"].data > 1)["depth"].data.tolist()
                [5.0, nan]
                >>> mesh.analysis.where(mesh["depth"].data > 1, drop=True).n_face
                1

                ```

        See Also:
            clip: Clamp values to a range instead of masking outside it.
            masked_values: Apply the active mask to the values, on demand.
        """
        var = self._ds._facade_variable("where", variable_name)
        result = _array_ops.where_values(np.asarray(var.data), cond, other, var.nodata)
        # With a non-NaN `other`, every no-data element is overwritten by it, so the result no
        # longer uses the source's sentinel to mark anything and declaring it would claim a
        # marker that is now an ordinary value. With the default NaN fill the gaps stay
        # missing, so the sentinel still describes them.
        overwrites_gaps = other is not None and not (
            isinstance(other, float) and np.isnan(other)
        )
        masked = self._ds._rewrap(
            var, result, nodata=None if overwrites_gaps else _KEEP
        )
        return self._trimmed_to(masked, var, cond) if drop else masked

    def _trimmed_to(self, masked: MeshDataset, var: Any, cond: Any) -> MeshDataset:
        """Cut a masked mesh down to the faces and steps a condition selected.

        Args:
            masked: The mesh :meth:`where` built.
            var: The variable the condition was applied to.
            cond: The condition, already known to broadcast onto the variable.

        Returns:
            MeshDataset: The trimmed mesh.

        Raises:
            ValueError: The variable is not on the faces, or nothing is selected.
        """
        if var.location != "face":
            raise ValueError(
                f"where: drop=True removes faces, and {var.name!r} is located on the "
                f"{var.location}s."
            )
        selected = np.broadcast_to(np.asarray(cond, dtype=bool), np.shape(var.data))
        if not selected.any():
            raise ValueError(
                "where: drop=True needs the condition to select at least one face; it "
                "selects none, which leaves no mesh to build."
            )
        # The faces are on the last axis unless the file stores time there.
        face_axis = selected.ndim - 1
        if face_axis and var.time_axis_index == face_axis:
            face_axis -= 1
        across = tuple(axis for axis in range(selected.ndim) if axis != face_axis)
        faces = np.flatnonzero(selected.any(axis=across))
        trimmed = masked._wrap_subset(
            *subset_mesh_by_faces(masked, [int(face) for face in faces])
        )
        if var.has_time:
            others = tuple(i for i in range(selected.ndim) if i != var.time_axis_index)
            steps = np.flatnonzero(selected.any(axis=others))
            if steps.size < selected.shape[var.time_axis_index]:
                trimmed = trimmed._select_steps(steps)
        return trimmed

    @renamed_arguments("0.100.0", test_values="test_elements")
    def isin(self, test_elements: Any, variable_name: str | None = None) -> MeshDataset:
        """Boolean mask where variable values are in `test_elements`.

        Args:
            test_elements: The values to test membership against. Named `test_values` until
                0.91.0; the old name still works as a keyword, with a warning.
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with boolean data.

        Examples:
            - Flag the faces of two land-use classes:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([3, 7])},
                ...     epsg=32631,
                ... )
                >>> mesh.analysis.isin([1, 7])["depth"].data.tolist()
                [False, True]

                ```
        """
        var = self._ds._facade_variable("isin", variable_name)
        values = np.asarray(var.data)
        domain = _array_ops.notnull(values, var.nodata)
        result = _array_ops.isin_values(values, test_elements, domain=domain)
        # A boolean membership mask is a different quantity from the data; it declares no gap.
        return self._ds._rewrap(var, result, nodata=None)

    def isnull(self, variable_name: str | None = None) -> MeshDataset:
        """Boolean mask of missing positions.

        Args:
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with boolean data.

        See Also:
            notnull: Inverse mask (non-missing positions).
            fillna: Replace missing values with a constant.

        """
        var = self._ds._facade_variable("isnull", variable_name)
        result = _array_ops.isnull(np.asarray(var.data), var.nodata)
        return self._ds._rewrap(var, result)

    def notnull(self, variable_name: str | None = None) -> MeshDataset:
        """Boolean mask of non-missing positions.

        Args:
            variable_name: Variable to act on (default: the only one).

        Returns:
            MeshDataset: A new dataset with boolean data.

        See Also:
            isnull: Inverse mask (missing positions).

        """
        var = self._ds._facade_variable("notnull", variable_name)
        result = _array_ops.notnull(np.asarray(var.data), var.nodata)
        return self._ds._rewrap(var, result)

    def stats(self) -> DataFrame:
        """Min, max, mean and standard deviation of each data variable.

        Spans every element and every step of a variable, with its declared no-data value
        skipped. `NetCDFBase.stats` answers the same four statistics for a raster's bands; this
        is the mesh's counterpart.

        Returns:
            DataFrame: One row per data variable, indexed by its name, with `min`, `max`,
            `mean` and `std` columns.

        Examples:
            - Two faces over two steps, values 1 to 4:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 3.0], [2.0, 4.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> float(mesh.analysis.stats().loc["d"]["mean"])
                2.5

                ```
        """
        rows = {}
        for name, var in self._ds._data_variables.items():
            data = var.data
            if data is None:
                continue
            values = gaps_as_nan(np.asarray(data, dtype="float64"), var.nodata)
            rows[name] = {
                "min": float(np.nanmin(values)),
                "max": float(np.nanmax(values)),
                "mean": float(np.nanmean(values)),
                "std": float(np.nanstd(values)),
            }
        return DataFrame.from_dict(rows, orient="index")

    def broadcast_equals(self, other: Any) -> bool:
        """Whether two meshes hold the same values once length-1 axes are stretched.

        :meth:`equals` with broadcasting: a variable carrying one step compares equal to the
        same value repeated at every step, where `equals` counts the differing length as a
        difference. `NetCDFBase.broadcast_equals` answers the same question for a cube.

        Everything else `equals` compares is still compared -- node coordinates, face
        connectivity, CRS and variable names. Only the value shapes are relaxed, so two meshes
        with different geometry are never equal here either.

        Args:
            other: The dataset to compare against. Anything that is not a `MeshDataset`
                answers `False` rather than raising.

        Returns:
            bool: `True` when every shared variable's values agree after broadcasting.

        Examples:
            - One step compares equal to the same value at three steps:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> def build(values):
                ...     return MeshDataset.from_arrays(
                ...         node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...         node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...         face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...         data={"d": np.array(values)},
                ...         data_locations={"d": "face"},
                ...     )
                >>> build([[5.0, 5.0]]).analysis.broadcast_equals(
                ...     build([[5.0, 5.0], [5.0, 5.0], [5.0, 5.0]])
                ... )
                True

                ```
        """
        if not isinstance(other, type(self._ds)):
            return False
        # The TOPOLOGY and CRS checks are `equals`' own, reused rather than skipped: comparing
        # only names and values answered True for a unit quad against a ten-unit one, which is
        # a second relaxation this member never promised. Only the value-SHAPE comparison below
        # is relaxed, which is what "equals with broadcasting" means.
        if not self._mesh_equals(other):
            return False
        if self._ds.epsg != other.epsg:
            return False
        mine = self._ds._data_variables
        theirs = other._data_variables
        if set(mine) != set(theirs):
            return False
        agree = True
        for name, var in mine.items():
            left = np.asarray(var.data, dtype="float64")
            right = np.asarray(theirs[name].data, dtype="float64")
            try:
                # `broadcast_arrays` is the whole difference from `equals`: a length-1 axis is
                # stretched rather than counted as a mismatch.
                wide_left, wide_right = np.broadcast_arrays(left, right)
            except ValueError:
                agree = False
                break
            if not np.array_equal(wide_left, wide_right, equal_nan=True):
                agree = False
                break
        return agree

    def extract_series(self, features: Any, variable_name: str) -> SamplingDataset:
        """Read a variable's series at each feature, as a :class:`SamplingDataset`.

        The mesh counterpart of `DatasetCollection.extract_series`: one value per feature per
        step, carried in the sampling type #1758 introduced, with the features as its stations
        and the mesh's own time coordinate as its axis.

        Built on :meth:`sample`, which answers one step at a time, so the two cannot disagree
        about which element a point falls in.

        Args:
            features: A `FeatureCollection` or GeoDataFrame to read at. A `name` column is
                supplied positionally when absent, and non-point geometry is read at its
                centroid.
            variable_name: The data variable to read.

        Returns:
            SamplingDataset: Stations carrying a `(n_step, n_feature)` block per variable.

        Raises:
            KeyError: If the mesh carries no variable of that name.
            ValueError: If the variable carries no time axis -- there is no series to extract,
                and `analysis.sample` is the single-step read.
        """
        # Imported in-function to break two cycles: `feature.series` reaches back into the mesh
        # types for its geometry handling, and `dataset` imports this engines package, so the
        # stamp helper cannot be imported at module level either. `_variable_time_coord` is
        # REUSED rather than reimplemented -- it falls back to positions when a variable's
        # stored stamps do not match its own step count, and a second copy of that rule is how
        # the two would drift.
        from pyramids.feature.series import (
            STATION,
            SamplingDataset,
            SamplingVariable,
            SeriesAxis,
            as_named_locations,
        )
        from pyramids.netcdf.ugrid.dataset import _variable_time_coord

        variables = self._ds._data_variables
        if variable_name not in variables:
            raise KeyError(
                f"extract_series: the mesh carries no variable {variable_name!r}; it has "
                f"{sorted(variables)}."
            )
        # `as_named_locations` is the shared invariant, not a convenience: its own docstring
        # says every `SamplingDataset` producer has to satisfy it, "so the conversion lives
        # here once rather than three times". Wrapping the frame in a bare `FeatureCollection`
        # instead made any layer without a `name` column raise `the 'station' group has no
        # 'name' column` -- which is most layers a caller actually has.
        stations = as_named_locations(features, STATION, crs=self._ds.epsg)
        # Points are read directly; only other geometry goes through `.centroid`. Centroiding
        # unconditionally works but makes geopandas warn "Geometry is in a geographic CRS,
        # results from 'centroid' are likely incorrect" on every lat/lon point layer -- true of
        # a polygon, noise for a point that is already its own centre.
        geometry = stations.geometry
        if bool((geometry.geom_type == "Point").all()):
            xs = np.asarray(geometry.x, dtype="float64")
            ys = np.asarray(geometry.y, dtype="float64")
        else:
            centres = geometry.centroid
            xs = np.asarray(centres.x, dtype="float64")
            ys = np.asarray(centres.y, dtype="float64")
        var = variables[variable_name]
        if not var.has_time:
            raise ValueError(
                f"extract_series: variable {variable_name!r} carries no time axis, so there is "
                f"no series to extract. Use `analysis.sample` for a single-step read."
            )
        stamps = np.asarray(_variable_time_coord(var), dtype="float64")
        # Located ONCE, then gathered for every step at once. Calling `sample` per step
        # rebuilt `MeshSpatialIndex(mesh)` and re-resolved the same points each time --
        # measured at 1.1 / 2.3 / 8.5 ms per step for 400 / 1600 / 6400 faces, so a long series
        # spent nearly all of its time rebuilding an index that never changes.
        located = np.asarray(
            self._locate_elements(
                variable_name, var, self._ds.mesh, xs, ys, "contains"
            ),
            dtype="int64",
        )
        values = np.asarray(var.data, dtype="float64")
        # A point outside every element reads as a gap rather than wrapping to index -1.
        safe = np.where(located >= 0, located, 0)
        gathered = np.where(located >= 0, values[..., safe], np.nan)
        # Any middle axis (layers) is flattened into the step axis, as `to_xyz` does, so the
        # block stays `(n_step, n_feature)` whatever the variable's rank.
        block = gathered.reshape(-1, gathered.shape[-1])
        sampled = SamplingVariable(
            name=variable_name,
            location=STATION,
            shape=block.shape,
            _data=block,
            nodata=var.nodata,
        )
        return SamplingDataset(
            stations=stations,
            cross_sections=None,
            variables={variable_name: sampled},
            axis=SeriesAxis(values=stamps),
            crs_wkt=stations.crs.to_wkt() if stations.crs is not None else None,
        )

    def _mesh_equals(self, other: MeshDataset) -> bool:
        """Compare mesh topology and coordinate arrays."""
        mine, theirs = self._ds._mesh, other._mesh
        return (
            np.array_equal(mine.node_x, theirs.node_x)
            and np.array_equal(mine.node_y, theirs.node_y)
            and self._ds._same_topology_connectivity(mine, theirs)
        )

    @staticmethod
    def _vars_value_equal(
        vars_a: dict[str, MeshVariable],
        vars_b: dict[str, MeshVariable],
    ) -> bool:
        """Compare variable values ignoring nodata/NaN positions."""
        for name in vars_a:
            va, vb = vars_a[name], vars_b[name]
            if va.data is None and vb.data is None:
                continue
            if va.data is None or vb.data is None:
                return False
            if not array_equals(
                np.asarray(va.data),
                np.asarray(vb.data),
                va.nodata,
                vb.nodata,
            ):
                return False
        return True

    @staticmethod
    def _nodata_matches(a, b) -> bool:
        """Return True when two nodata sentinels are semantically equal."""
        if a is None or b is None:
            return a is b
        if isinstance(a, float) and isinstance(b, float):
            return a == b or (np.isnan(a) and np.isnan(b))
        result: bool = a == b
        return result

    @staticmethod
    def _vars_identical(
        vars_a: dict[str, MeshVariable],
        vars_b: dict[str, MeshVariable],
    ) -> bool:
        """Strict per-variable comparison (dtype, nodata, values)."""
        for name in vars_a:
            va, vb = vars_a[name], vars_b[name]
            if not _MeshAnalysis._nodata_matches(va.nodata, vb.nodata):
                return False
            if va.data is None and vb.data is None:
                continue
            if va.data is None or vb.data is None:
                return False
            if not array_identical(np.asarray(va.data), np.asarray(vb.data)):
                return False
        return True

    def _crs_identical(self, other: MeshDataset) -> bool:
        """Semantic CRS comparison, falling back to WKT string."""
        mine, theirs = self._ds.crs, other.crs
        if mine is not None and theirs is not None:
            return bool(mine == theirs)
        return self._ds._crs_wkt == other._crs_wkt

    def equals(self, other: object) -> bool:
        """Value equality — same mesh, same variable values at non-missing positions.

        Compares node coordinates, face connectivity, CRS (by EPSG),
        variable names, and per-variable values (ignoring positions
        where either side is nodata/NaN).

        Args:
            other: The object to compare against. Returns `False`
                immediately if *other* is not a `MeshDataset`.

        Returns:
            `True` when the two datasets are value-equal.

        See Also:
            identical: Strict comparison that also checks dtype,
                nodata sentinels, CRS WKT, and global attributes.
        """
        result = False
        if isinstance(other, _MeshFacades):
            mine, theirs = self._ds, cast("MeshDataset", other)
            result = (
                self._mesh_equals(theirs)
                and mine.epsg == theirs.epsg
                and set(mine._data_variables) == set(theirs._data_variables)
                and self._vars_value_equal(mine._data_variables, theirs._data_variables)
            )
        return result

    def identical(self, other: object) -> bool:
        """Strict equality — same dtype, same values, same nodata, same attributes.

        Everything must match exactly, including NaN positions, dtypes,
        nodata sentinels, CRS WKT, and global attributes. The `history` attribute is left out:
        it says when each step ran, not what the mesh holds.

        Args:
            other: The object to compare against. Returns `False`
                immediately if *other* is not a `MeshDataset`.

        Returns:
            `True` when the two datasets are bitwise-identical.

        See Also:
            equals: Looser comparison that ignores nodata positions,
                dtype differences, and attribute mismatches.
        """
        result = False
        if isinstance(other, _MeshFacades):
            mine, theirs = self._ds, cast("MeshDataset", other)
            # Not `history`: its lines carry the time of day an operation ran, so the same steps
            # taken twice would compare as different.
            my_attributes, their_attributes = (
                {k: v for k, v in ds._global_attributes.items() if k != "history"}
                for ds in (mine, theirs)
            )
            result = (
                self._mesh_equals(theirs)
                and self._crs_identical(theirs)
                and my_attributes == their_attributes
                and set(mine._data_variables) == set(theirs._data_variables)
                and self._vars_identical(mine._data_variables, theirs._data_variables)
            )
        return result

    def focal_mean(
        self,
        rings: int = 1,
        variable_name: str | None = None,
        reach: Any = None,
    ) -> np.ndarray:
        """The mean of each face's k-ring neighbourhood, centre included (issue #1376).

        The mesh counterpart of the raster ``focal_mean``. The raster version aggregates over a
        ``(2*radius+1)`` **pixel window**, which has no meaning here — faces have neither a
        row/column address nor a fixed neighbour count. This aggregates over the faces within
        ``rings`` hops of the face adjacency instead, which is why the parameter is ``rings``
        and not ``radius``.

        Boundary faces aggregate over whatever neighbours they have: no padding, no fabricated
        values. ``nodata`` faces are excluded, and so are inactive ones when the variable
        carries an active mask — a dry neighbour should not drag a wet face's mean down.

        Args:
            rings: Adjacency hops the neighbourhood spans. Defaults to 1.
            variable_name: Variable to act on (default: the only one).
            reach: A neighbourhood matrix to reuse across calls, built with
                ``pyramids.netcdf.ugrid.focal.neighbourhood(ds.mesh, rings)``. Without it each
                call builds its own, so a sweep over many variables or steps rebuilds the same
                sparse power every time. Leave ``rings`` at its default when passing it.

        Returns:
            numpy.ndarray: Per-face mean of length ``n_face``; ``NaN`` where the neighbourhood
            holds no usable value.

        Raises:
            ValueError: ``rings`` is less than 1, or the variable is not one value per face.

        See Also:
            focal_std: Spread over the same neighbourhood.
            focal_apply: An arbitrary aggregation over the same neighbourhood.
        """
        # Focal windows walk the face-adjacency graph; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("focal_mean")
        var, values, active = self._ds._focal_inputs("focal_mean", variable_name)
        return _focal.focal_mean(
            mesh,
            values,
            rings=rings,
            nodata=var.nodata,
            active=active,
            reach=reach,
        )

    def focal_std(
        self,
        rings: int = 1,
        variable_name: str | None = None,
        reach: Any = None,
    ) -> np.ndarray:
        """The standard deviation of each face's k-ring neighbourhood (issue #1376).

        The spread counterpart of :meth:`focal_mean`, with the same neighbourhood, exclusion
        and boundary conventions.

        Args:
            rings: Adjacency hops the neighbourhood spans. Defaults to 1.
            variable_name: Variable to act on (default: the only one).
            reach: A neighbourhood matrix to reuse across calls, built with
                ``pyramids.netcdf.ugrid.focal.neighbourhood(ds.mesh, rings)``. Without it each
                call builds its own, so a sweep over many variables or steps rebuilds the same
                sparse power every time. Leave ``rings`` at its default when passing it.

        Returns:
            numpy.ndarray: Per-face population standard deviation; ``NaN`` where the
            neighbourhood holds no usable value.

        Raises:
            ValueError: ``rings`` is less than 1, or the variable is not one value per face.

        See Also:
            focal_mean: The mean over the same neighbourhood.
        """
        mesh = self._ds._require_mesh2d("focal_std")
        var, values, active = self._ds._focal_inputs("focal_std", variable_name)
        return _focal.focal_std(
            mesh,
            values,
            rings=rings,
            nodata=var.nodata,
            active=active,
            reach=reach,
        )

    def focal_apply(
        self,
        func: Any,
        rings: int = 1,
        variable_name: str | None = None,
        reach: Any = None,
    ) -> np.ndarray:
        """Aggregate each face's k-ring neighbourhood with ``func`` (issue #1376).

        ``func`` receives the 1-D array of usable values in one neighbourhood and returns a
        scalar, so ``np.ptp``, ``np.median`` or a lambda all work. Unlike :meth:`focal_mean`
        and :meth:`focal_std` this cannot be computed for all faces at once, so it visits each
        face in turn — noticeably slower on a large mesh, which is the price of an arbitrary
        aggregation.

        Args:
            func: Callable taking a 1-D array and returning a scalar.
            rings: Adjacency hops the neighbourhood spans. Defaults to 1.
            variable_name: Variable to act on (default: the only one).
            reach: A neighbourhood matrix to reuse across calls, built with
                ``pyramids.netcdf.ugrid.focal.neighbourhood(ds.mesh, rings)``. Without it each
                call builds its own, so a sweep over many variables or steps rebuilds the same
                sparse power every time. Leave ``rings`` at its default when passing it.

        Returns:
            numpy.ndarray: Per-face aggregate; ``NaN`` where the neighbourhood holds no usable
            value, so ``func`` is never handed an empty array.

        Raises:
            ValueError: ``rings`` is less than 1, or the variable is not one value per face.

        See Also:
            focal_mean: The vectorised mean, when that is all you need.
        """
        mesh = self._ds._require_mesh2d("focal_apply")
        var, values, active = self._ds._focal_inputs("focal_apply", variable_name)
        return _focal.focal_apply(
            mesh,
            values,
            func,
            rings=rings,
            nodata=var.nodata,
            active=active,
            reach=reach,
        )

    def sieve(
        self,
        threshold: int,
        variable_name: str | None = None,
        *,
        method: str = "blank",
        mask: Any = None,
    ) -> MeshDataset:
        """Remove the small patches of a mesh, below *threshold* faces.

        Args:
            threshold: The smallest patch, in faces, that is kept.
            variable_name: Variable to sieve (default: the only one).
            method: `"blank"` (the default) sets to NaN every separate piece of the mesh
                smaller than `threshold`, whatever its values. `"merge"` is what the
                raster `sieve` does: a patch is a group of adjacent faces holding the same
                value, and a small one takes the value of its largest neighbour. A small patch
                with no neighbour large enough, or cut off by gaps, stays as it is.
            mask: One boolean per face, `True` where the face takes part. The others keep
                their value, lend it to nobody and separate the patches either side of them.
                `None` (the default) lets every face take part.

        Returns:
            MeshDataset: A new dataset with the small patches blanked or merged.

        Raises:
            ValueError: `method` is unknown, `mask` is not one value per face, or the
                variable is not on the faces or has more than one time step (select a single
                step first).

        Examples:
            - One odd face among equal ones takes its neighbours' value:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
                ...     node_y=np.array([0.0, 1.0, 0.0, 1.0, 0.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]]),
                ...     data={"land": np.array([1, 1, 5])},
                ... )
                >>> mesh.analysis.sieve(2, method="merge")["land"].data.tolist()
                [1, 1, 1]

                ```

        See Also:
            proximity: Compute graph distances from target faces.

        """
        # Sieve removes small connected face components; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("sieve")
        var = self._ds._facade_variable("sieve", variable_name)
        data = np.asarray(var.data)
        if data.ndim > 1:
            raise ValueError(
                "sieve requires a single time step; select a time "
                "step first to reduce temporal data to 1-D."
            )
        if method not in ("blank", "merge"):
            raise ValueError(
                f"sieve: method must be 'blank' or 'merge', got {method!r}."
            )
        if var.location != "face":
            raise ValueError(
                f"sieve: {var.name!r} is located on the {var.location}s, and patches are "
                "groups of faces."
            )
        taking_part = None
        if mask is not None:
            taking_part = np.asarray(mask, dtype=bool)
            if taking_part.shape != (mesh.n_face,):
                raise ValueError(
                    f"sieve: mask needs one value per face -- {mesh.n_face}, got shape "
                    f"{taking_part.shape}."
                )
        if method == "blank":
            result = _graph.sieve(mesh, data, threshold, taking_part)
        else:
            held = _array_ops.notnull(data, var.nodata)
            result = _graph.merge_small_patches(
                mesh,
                data,
                threshold,
                held if taking_part is None else held & taking_part,
            )
        return self._ds._rewrap(var, result)

    def proximity(
        self,
        target_faces: Any = None,
        *,
        variable_name: str | None = None,
        target_values: Any = None,
        distance_units: str = "FACES",
        max_distance: float | None = None,
    ) -> np.typing.NDArray:
        """Distance from every face to the nearest target face.

        The targets are named by index with `target_faces`, or found in a variable as the
        raster `proximity` finds them: the faces holding one of `target_values`, or any
        value but zero.

        Args:
            target_faces: The indices of the target faces. An index outside the mesh is
                ignored.
            variable_name: The face variable to find the targets in, when `target_faces` is
                left out (default: the only one).
            target_values: The values that make a face a target. `None` takes every face
                holding a value other than zero.
            distance_units: `"FACES"` (the default) counts the faces crossed. `"GEO"`
                measures straight between face centres in the CRS's units, the raster's
                default.
            max_distance: Report nothing further away than this, in the same units.

        Returns:
            np.ndarray: One distance per face. For `"FACES"`, whole numbers with `-1` where
            no target can be reached; for `"GEO"`, floating point with `NaN` there.

        Raises:
            ValueError: `target_faces` is combined with `variable_name` or
                `target_values`, `distance_units` is unknown, `max_distance` is
                negative, or the variable is not one value per face.

        Examples:
            - From the first of three triangles, in faces and then in map units:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]) * 10,
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]) * 10,
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"river": np.array([1, 0])},
                ... )
                >>> mesh.analysis.proximity([0]).tolist()
                [0, 1]
                >>> mesh.analysis.proximity(distance_units="GEO").tolist()
                [0.0, 10.0]

                ```

        See Also:
            sieve: Remove small patches of faces.
        """
        if distance_units not in ("FACES", "GEO"):
            raise ValueError(
                f"proximity: distance_units must be 'FACES' or 'GEO', got "
                f"{distance_units!r}."
            )
        if max_distance is not None and max_distance < 0:
            raise ValueError(
                f"proximity: max_distance must be >= 0, got {max_distance}."
            )
        # Proximity is graph distance over the face adjacency; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("proximity")
        if target_faces is None:
            targets = self._target_faces(mesh, variable_name, target_values)
        elif variable_name is not None or target_values is not None:
            raise ValueError(
                "proximity: name the targets with `target_faces`, or find them with "
                "`variable_name` / `target_values`, not both."
            )
        else:
            targets = np.atleast_1d(np.asarray(target_faces, dtype=np.intp))
            targets = targets[(targets >= 0) & (targets < mesh.n_face)]
        if distance_units == "FACES":
            distance = _graph.proximity(mesh, targets)
            unreached: float = -1
        else:
            distance = _graph.centre_distance(mesh, targets)
            unreached = np.nan
        if max_distance is not None:
            distance[distance > max_distance] = unreached
        return distance

    def _target_faces(
        self, mesh: Any, variable_name: str | None, target_values: Any
    ) -> np.typing.NDArray:
        """The faces :meth:`proximity` measures from, read out of a variable.

        Args:
            mesh: The mesh the variable sits on.
            variable_name: The face variable to read, or `None` for the only one.
            target_values: The values that make a face a target, or `None` for any but zero.

        Returns:
            np.ndarray: The indices of the target faces.

        Raises:
            ValueError: The variable is not one value per face.
        """
        var = self._ds._facade_variable("proximity", variable_name)
        values = np.asarray(var.data)
        if var.location != "face" or values.shape != (mesh.n_face,):
            raise ValueError(
                f"proximity: expected one value per face -- a 1-D array of {mesh.n_face}, "
                f"got shape {values.shape} on the {var.location}s. Select a single step "
                "first, e.g. with isel(time=...)."
            )
        domain = _array_ops.notnull(values, var.nodata)
        if target_values is None:
            wanted = domain & (values != 0)
        else:
            wanted = _array_ops.isin_values(values, target_values, domain=domain)
        return np.flatnonzero(wanted)

    def footprint(
        self, variable_name: str | None = None, exclude_values: Any = None
    ) -> gpd.GeoDataFrame | None:
        """The dissolved outline of the faces carrying valid values (#1379).

        The mesh counterpart of the raster ``footprint`` — "the real coverage of the values".
        Distinct from :meth:`bounding_polygon`, which dissolves **every** face and so describes
        the mesh *domain* rather than where data exists, and from :meth:`polygonize`, which
        returns one polygon per distinct value.

        "Valid" means not ``nodata`` and not NaN. It deliberately does **not** consult the
        per-timestep active mask: a dry element has a real value and is still covered by the
        data, so excluding it would conflate "no data here" with "dry here", which is the
        distinction issue #1331 exists to preserve. For the wet extent, mask first
        (:meth:`masked_values` or :meth:`where`) and take the footprint of that.

        Args:
            variable_name: Variable to act on (default: the only one).
            exclude_values: Values to leave out as well as the no-data value, e.g. `[0]` for
                the extent of a flood in a depth field that is zero where it is dry.

        Returns:
            GeoDataFrame | None: One row per separate outline in the mesh CRS, with the value
            `2.0` in a column named after the variable, as the raster `footprint` answers.
            `None`, with a logged warning, when no face is covered.

        Raises:
            ValueError: The variable is not one value per face (select a step first).

        !!! warning "Changed in 0.91.0"
            This returned a bare shapely geometry with no CRS (#1923).
            `footprint().union_all()` gives that geometry back.

        Examples:
            - The outline of the faces that are not dry:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, 0.0])},
                ... )
                >>> flood = mesh.analysis.footprint(exclude_values=[0])
                >>> flood.total_bounds.tolist(), flood.crs.to_epsg()
                ([0.0, 0.0, 1.0, 1.0], 4326)

                ```

        See Also:
            bounding_polygon: The whole mesh outline, data or not.
            polygonize: One polygon per distinct value.
        """
        # The footprint dissolves the valid faces into an outline; a 1D mesh has none (#1652).
        mesh = self._ds._require_mesh2d("footprint")
        var = self._ds._facade_variable("footprint", variable_name)
        values = np.asarray(var.data)
        covered = _array_ops.notnull(values, var.nodata)
        if exclude_values is not None:
            covered &= ~_array_ops.isin_values(values, exclude_values, domain=covered)
        outline = _graph.valid_footprint(mesh, np.where(covered, 1.0, np.nan))
        frame = None
        if outline.is_empty:
            logger.warning("footprint: %r holds no data on any face", var.name)
        else:
            parts = shapely.get_parts(outline)
            frame = gpd.GeoDataFrame(
                {var.name: np.full(len(parts), 2.0)},
                geometry=list(parts),
                crs=self._ds.crs,
            )
        return frame

    def zonal_stats(
        self,
        zones: Any,
        *,
        variable_name: str,
        stats: tuple[str, ...] = ("mean",),
        weighted: bool = True,
        time_index: int = 0,
    ) -> pd.DataFrame:
        """Aggregate a face variable within polygons, weighted by face area.

        The mesh counterpart of :func:`pyramids.dataset.ops._zonal.zonal_stats`. Each face
        is assigned to the zone whose polygon contains its centroid (the mesh analogue of a
        raster pixel's cell centre), then the shared
        :func:`pyramids.base._reductions.reduce_by_label` reduces the face values per zone.
        With ``weighted`` (the default) the **averaging** statistics (``mean`` / ``std`` /
        ``var``) are area-weighted, so a zone's mean is area-exact — a capability the raster
        path does not yet have. ``sum`` is always the plain Σ value (never an area integral),
        and ``count`` / ``min`` / ``max`` are weight-invariant.

        Args:
            zones: Polygons, as a :class:`~pyramids.feature.FeatureCollection` (or any
                object exposing ``geometry``, ``index`` and ``len``). CRS must match the
                mesh; reproject first if not.
            variable_name: Name of a **face-located** data variable.
            stats: Statistics per zone, any of ``"mean"``, ``"sum"``, ``"min"``, ``"max"``,
                ``"std"``, ``"var"``, ``"count"``. Defaults to ``("mean",)``.
            weighted: Area-weight the averaging statistics (``mean`` / ``std`` / ``var``).
                Defaults to True. ``sum`` / ``count`` / ``min`` / ``max`` are unaffected.
            time_index: Step for a temporal variable. Defaults to 0.

        Returns:
            pandas.DataFrame: Indexed like ``zones``; one column per statistic. A zone
            containing no face centroid is NaN (``count`` ``0.0``).

        Raises:
            ValueError: The variable is not face-located, or the zones' CRS disagrees with
                the mesh CRS.
        """
        # Zonal statistics aggregate the faces whose centroid falls in each zone (#1652).
        mesh = self._ds._require_mesh2d("zonal_stats")
        var, arr = self._ds._element_values(variable_name, time_index=time_index)
        if var.location != "face":
            raise ValueError(
                "mesh zonal_stats needs a face-located variable; "
                f"{variable_name!r} is on {var.location!r}."
            )
        zone_crs = getattr(zones, "crs", None)
        if zone_crs is not None and self._ds.epsg is not None:
            zone_epsg = zone_crs.to_epsg()
            if zone_epsg is not None and zone_epsg != self._ds.epsg:
                raise ValueError(
                    f"zonal_stats: zones CRS (EPSG:{zone_epsg}) does not match mesh CRS "
                    f"(EPSG:{self._ds.epsg}). Reproject the zones to the mesh CRS first."
                )
        geometries = list(zones.geometry)
        cx, cy = mesh.face_centroids
        centroids = shapely.points(cx, cy)
        tree = shapely.STRtree(geometries)
        # Face centroid within a zone polygon -> that zone. A centroid in more than one
        # (overlapping zones) keeps the first, mirroring a raster pixel landing in one cell.
        centroid_idx, zone_idx = tree.query(centroids, predicate="within")
        labels = np.full(mesh.n_face, -1, dtype=np.intp)
        for face_i, zone_i in zip(centroid_idx, zone_idx):
            if labels[face_i] == -1:
                labels[face_i] = zone_i
        n_zones = len(geometries)
        columns: dict[str, np.typing.NDArray] = {}
        # Area weighting applies only to the averaging statistics. `sum` stays the plain
        # Σ value (a weighted sum would be an area integral — a different quantity, and a
        # silent surprise); `count` / `min` / `max` are weight-invariant anyway.
        averaging = [s for s in stats if s in ("mean", "std", "var")]
        plain = [s for s in stats if s not in ("mean", "std", "var")]
        if weighted and averaging:
            columns.update(
                reduce_by_label(
                    arr, labels, n_zones, averaging, weights=mesh.face_areas
                )
            )
            if plain:
                columns.update(reduce_by_label(arr, labels, n_zones, plain))
        else:
            columns.update(reduce_by_label(arr, labels, n_zones, list(stats)))
        return pd.DataFrame({stat: columns[stat] for stat in stats}, index=zones.index)

    def _locate_elements(
        self, variable_name: str, var: Any, mesh: Any, xs: Any, ys: Any, method: str
    ) -> Any:
        """Resolve points to element indices, `-1` where a point falls outside.

        Lifted out of :meth:`sample` so :meth:`extract_series` can locate once and reuse the
        result for every step, instead of rebuilding `MeshSpatialIndex` per step. Keeping it in
        one place also keeps the two from disagreeing about which element holds a point.

        Args:
            variable_name: The variable, for the error messages.
            var: The variable, for its location.
            mesh: The `Mesh2d` to index.
            xs: Point x-coordinates.
            ys: Point y-coordinates.
            method: `"contains"` (face variables only) or `"nearest"`.

        Returns:
            np.ndarray: One element index per point, `-1` where none matched.

        Raises:
            ValueError: If `method` is unknown, `"contains"` is asked of a node variable, or
                the variable is on neither `face` nor `node`.
        """
        index = MeshSpatialIndex(mesh)
        if var.location == "face":
            if method == "contains":
                idx = index.locate_faces(xs, ys)
            elif method == "nearest":
                idx = np.atleast_1d(index.locate_nearest_face(xs, ys)).ravel()
            else:
                raise ValueError(
                    f"sample method must be 'contains' or 'nearest', got {method!r}"
                )
        elif var.location == "node":
            # A node is a point, so "contains" has no meaning here — only "nearest"
            # applies. Reject "contains" rather than silently doing a nearest lookup, as
            # the docstring promises.
            if method == "contains":
                raise ValueError(
                    "sample method='contains' is only valid for a face-located variable; "
                    f"{variable_name!r} is on 'node' — use method='nearest'."
                )
            if method != "nearest":
                raise ValueError(
                    f"sample method must be 'contains' or 'nearest', got {method!r}"
                )
            idx = np.atleast_1d(index.locate_nearest_node(xs, ys)).ravel()
        else:
            raise ValueError(
                f"sample supports 'face' and 'node' variables; {variable_name!r} is on "
                f"{var.location!r}."
            )
        return idx

    def sample(
        self,
        variable_name: str | None = None,
        x: float | np.ndarray | None = None,
        y: float | np.ndarray | None = None,
        *,
        points: FeatureCollection | gpd.GeoDataFrame | DataFrame | None = None,
        method: str = "contains",
        time_index: int = 0,
    ) -> np.typing.NDArray:
        """Sample a mesh variable at point locations.

        The mesh counterpart of :meth:`pyramids.dataset.engines.analysis._Analysis.sample`. Where the raster
        version inverts an affine geotransform to find the pixel under each point, a mesh
        resolves the point to an element through :class:`MeshSpatialIndex`: a face-located
        variable by which face contains the point (``method="contains"``) or the nearest
        face centroid (``method="nearest"``); a node-located variable by nearest node.

        Args:
            variable_name: Name of the data variable (default: the only one).
            x: Query x-coordinate(s), in the mesh CRS.
            y: Query y-coordinate(s), in the mesh CRS.
            points: The locations as a table instead of `x` and `y`, which is how the
                raster `sample` takes them: point features, reprojected when they declare
                another CRS, or a `DataFrame` with `x` and `y` columns in the mesh CRS.
            method: ``"contains"`` (point-in-face, face variables only) or ``"nearest"``.
                Defaults to ``"contains"``.
            time_index: Step for a temporal variable. Defaults to 0.

        Returns:
            numpy.ndarray: One value per query point; NaN where a ``"contains"`` query
            falls outside every face.

        Raises:
            ValueError: An unknown ``method``, ``"contains"`` on a non-face variable, or a
                variable located on edges (unsupported); neither or both of `points` and
                `x` / `y` are given; or `points` holds something other than points.
            TypeError: `points` is not a table.

        Examples:
            - At one x and y, and at a table of points:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, 7.0])},
                ...     epsg=32631,
                ... )
                >>> import pandas as pd
                >>> mesh.analysis.sample("depth", 0.5, 0.5).tolist()
                [5.0]
                >>> gauges = pd.DataFrame({"x": [1.5, 9.0], "y": [0.5, 0.5]})
                >>> mesh.analysis.sample(points=gauges).tolist()
                [7.0, nan]

                ```
        """
        # Sampling resolves each point to a face through the spatial index (#1652).
        mesh = self._ds._require_mesh2d("sample")
        variable_name = self._ds._facade_variable("sample", variable_name).name
        var, arr = self._ds._element_values(variable_name, time_index=time_index)
        if (x is None) != (y is None) or (x is None) == (points is None):
            raise ValueError("sample: give either `points`, or both `x` and `y`.")
        if points is not None:
            x, y = self._ds._point_coordinates("sample", "points", points)
        xs = np.atleast_1d(np.asarray(x, dtype="float64"))
        ys = np.atleast_1d(np.asarray(y, dtype="float64"))
        idx = self._locate_elements(variable_name, var, mesh, xs, ys, method)
        out = np.full(len(xs), np.nan, dtype="float64")
        inside = idx >= 0
        out[inside] = arr[idx[inside]]
        return out

    def sample_line(self, line: Any, variable_name: str | None = None) -> Any:
        """Sample a variable along a line, ordered by distance along it.

        One sample per *crossing*, at the midpoint of each part of the line-face intersection.
        A line that leaves a face and re-enters it is sampled once per entry, so
        ``face_indices`` can repeat -- see :func:`pyramids.netcdf.ugrid.vector_ops.sample_line`.

        Args:
            line: A shapely ``LineString``, or a sequence of coordinates.
            variable_name: The variable to sample, or ``None`` for the only one.

        Returns:
            tuple: ``(distances, values, face_indices)``, one entry per crossing in
            along-line order. A crossed face without data reads as `NaN`. `face_indices` is
            not unique when the line re-enters a face.

        Raises:
            ValueError: ``variable_name`` is ``None`` while the dataset holds no variable or
                more than one, or the variable's last axis does not match ``n_face``.
        """
        # Sampling along a line crosses the faces the line traverses (#1652).
        mesh = self._ds._require_mesh2d("sample_line")
        var = self._ds._facade_variable("sample_line", variable_name)
        return _vector_ops.sample_line(
            mesh,
            self._ds._gap_free(var),
            line,
        )

    def sample_random(
        self,
        n: int,
        variable_name: str | None = None,
        seed: int | None = None,
    ) -> tuple:
        """Draw *n* spatially random samples from the mesh domain.

        Args:
            n: Number of samples.
            variable_name: Variable to sample (default: the only one).
            seed: RNG seed for reproducibility.

        Returns:
            ``(x, y, values)`` — arrays of length *n*.

        See Also:
            extract: Sample at specific coordinates rather than random
                ones.

        """
        # Random sampling draws points inside faces and reads the face values (#1652).
        mesh = self._ds._require_mesh2d("sample_random")
        var = self._ds._facade_variable("sample_random", variable_name)
        result = _analysis.sample_random(
            mesh,
            self._ds._gap_free(var),
            n,
            seed,
        )
        return result

    def extract(
        self,
        x: Any = None,
        y: Any = None,
        variable_name: str | None = None,
        *,
        exclude_value: Any = None,
    ) -> np.typing.NDArray:
        """Every value a variable holds, with the gaps left out, as the raster `extract` gives.

        Args:
            x: Deprecated, with `y`: query x-coordinates. Reading values at points is
                :meth:`sample`.
            y: Deprecated, with `x`: query y-coordinates.
            variable_name: Variable to extract (default: the only one).
            exclude_value: A value, or several, to leave out as well as the no-data value.

        Returns:
            np.ndarray: The values as one flat array, in element order, one step after another
            for a temporal variable. With `x` and `y`, one value per point instead, and one
            row per step for a temporal variable, `NaN` outside the mesh.

        Raises:
            ValueError: Only one of `x` and `y` is given, or `exclude_value` is combined
                with them.

        !!! warning "Changed in 0.91.0"
            `extract(x, y)` is deprecated and will be removed in 0.100.0 (#1923). In its place,
            :meth:`sample` reads one step, needs `method="nearest"` for a node variable and
            answers `NaN` in a gap; :meth:`extract_series` reads every step of a variable on
            the faces.

        Examples:
            - The values without the gap, and without the zeros:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"z": np.array([0.0, 2.0, np.nan, 4.0])},
                ...     data_locations={"z": "node"},
                ... )
                >>> mesh.analysis.extract().tolist()
                [0.0, 2.0, 4.0]
                >>> mesh.analysis.extract(exclude_value=0).tolist()
                [2.0, 4.0]

                ```

        See Also:
            sample: Read the values at points.
            sample_random: Draw spatially random samples.
        """
        if x is None and y is None:
            var = self._ds._facade_variable("extract", variable_name)
            values = np.asarray(var.data)
            wanted = _array_ops.notnull(values, var.nodata)
            if exclude_value is not None:
                wanted &= ~_array_ops.isin_values(values, exclude_value, domain=wanted)
            return cast("np.typing.NDArray", values[wanted])
        if x is None or y is None or exclude_value is not None:
            raise ValueError(
                "extract: reading at points takes both `x` and `y` and nothing else; use "
                "`sample` for it."
            )
        # Extraction locates the containing face for each query point (#1652).
        mesh = self._ds._require_mesh2d("extract")
        warnings.warn(
            "`extract(x, y)` is deprecated and will be removed in 0.100.0; use "
            '`sample(variable_name, x, y)`, with `method="nearest"` for a node variable. It '
            "reads one step, `time_index`, and answers NaN in a gap; `extract_series` reads "
            "every step of a variable on the faces. `extract()` answers every value the "
            "variable holds, as on `Dataset`.",
            DeprecationWarning,
            stacklevel=2,
        )
        var = self._ds._facade_variable("extract", variable_name)
        result = _analysis.extract_points(
            mesh,
            np.asarray(var.data),
            np.atleast_1d(np.asarray(x, dtype=float)),
            np.atleast_1d(np.asarray(y, dtype=float)),
            var.location,
        )
        return result

    def get_histogram(
        self,
        bins: int = 256,
        value_range: tuple[float, float] | None = None,
        variable_name: str | None = None,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
        include_out_of_range: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The variable's value distribution as data (issue #1375).

        The mesh counterpart of the raster ``get_histogram``. :meth:`plot_histogram` could
        already *draw* the distribution but gave no way to obtain it; both mask no-data through
        the same helper, so these counts describe exactly the samples those bars show.

        Args:
            bins: Number of equal-width bins. Defaults to 256.
            value_range: Deprecated: `(low, high)` to bin within. Use `min_value` and
                `max_value`.
            variable_name: Variable to act on (default: the only one).
            min_value: Low end of the binned range. `None` takes the smallest value.
            max_value: High end of the binned range. `None` takes the largest value.
            include_out_of_range: Count the values outside the range in the first and last
                bins instead of leaving them out.

        Returns:
            tuple: ``(counts, edges)`` -- per-bin counts and the ``bins + 1`` edges, in the
            variable's own units.

        Raises:
            ValueError: Nothing survives the no-data masking, so there is no distribution;
                `value_range` is combined with `min_value` or `max_value`; or the range
                is upside down.

        Examples:
            - Two bins from 0 to 10, with 12 counted in the last one:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"z": np.array([1.0, 2.0, 7.0, 12.0])},
                ...     data_locations={"z": "node"},
                ... )
                >>> counts, edges = mesh.analysis.get_histogram(
                ...     2, min_value=0, max_value=10, include_out_of_range=True
                ... )
                >>> counts.tolist(), edges.tolist()
                ([2, 2], [0.0, 5.0, 10.0])

                ```

        See Also:
            plot_histogram: The same distribution, drawn.
            summary: Per-variable min / max / mean / std over the whole mesh.
        """
        var = self._ds._facade_variable("get_histogram", variable_name)
        if value_range is not None:
            if min_value is not None or max_value is not None:
                raise ValueError(
                    "get_histogram: `value_range` is the old spelling of `min_value` and "
                    "`max_value`; give one or the other."
                )
            warnings.warn(
                "`get_histogram(value_range=...)` is deprecated and will be removed in "
                "0.100.0; use `min_value=` and `max_value=`.",
                DeprecationWarning,
                stacklevel=2,
            )
            min_value, max_value = value_range
        return _analysis.histogram(
            np.asarray(var.data),
            var.nodata,
            bins,
            min_value=min_value,
            max_value=max_value,
            include_out_of_range=include_out_of_range,
        )

    def _faces_with_data(
        self, operation: str, variable_name: str, time_index: int
    ) -> np.typing.NDArray:
        """Which faces hold data at one step: neither a gap nor dry.

        The one definition :meth:`domain_area` and :meth:`count_domain_cells` share, so the
        area and the count can never describe two different sets of faces.

        Args:
            operation: The calling method's name, for the message.
            variable_name: The face variable to read.
            time_index: The step read from a temporal variable.

        Returns:
            np.ndarray: One boolean per face.

        Raises:
            ValueError: The variable is not located on the faces, or is not one value per face
                once a step is taken.
        """
        location = self._ds._facade_variable(operation, variable_name).location
        if location != "face":
            raise ValueError(
                f"{operation}: {variable_name!r} is located on the {location}s, and only a "
                "face variable covers an area. Remap it first with "
                "`to_location('face', ...)`."
            )
        _, values = self._ds._element_values(
            variable_name, time_index, apply_active=True
        )
        return np.asarray(np.isfinite(values))

    def _face_ground_areas(self, unit: str) -> np.typing.NDArray:
        """The ground area of every face, on the ellipsoid when the CRS is geographic.

        Args:
            unit: `m2`, `km2` or `ha`.

        Returns:
            np.ndarray: One area per face, in `unit`.

        Raises:
            CRSError: The mesh has no CRS, so its coordinates have no size on the ground.
            ValueError: `unit` is not recognised.
        """
        scale = _area_scale(unit)
        crs = self._ds.crs
        if crs is None:
            raise CRSError(
                f"domain_area: unit={unit!r} needs a CRS to measure the ground with, and "
                "this mesh has none. Declare one with `spatial.set_crs`, or leave `unit` out "
                "for the area in the mesh's own coordinate units."
            )
        if crs.is_geographic:
            areas = np.array(
                [
                    geodesic_geometry_area(face, crs=crs, unit=unit)
                    for face in self._ds._build_geometries("face")
                ],
                dtype="float64",
            )
        else:
            # Metres per CRS unit, so an area takes it squared -- as `Cell.cell_area` does.
            metres = crs.axis_info[0].unit_conversion_factor
            areas = self._ds.mesh.face_areas * metres**2 / scale
        return cast("np.typing.NDArray", areas)

    def domain_area(
        self,
        variable_name: str | None = None,
        *,
        unit: str | None = None,
        time_index: int = -1,
    ) -> float:
        """Area of the mesh, or of the faces a variable holds data on.

        Naming a variable answers the question the raster `domain_area` answers: how much area
        the data covers. A face counts when it holds a value and is not dry, exactly the faces
        :meth:`count_domain_cells` counts.

        Args:
            variable_name: Measure only the faces this variable holds data on. `None` (the
                default) measures the whole mesh.
            unit: `m2`, `km2` or `ha` for the area on the ground: on the ellipsoid for a
                geographic CRS, and converted from the CRS's linear unit for a projected one.
                `None` (the default) gives the plain area in the mesh's own coordinate units,
                which on a geographic mesh is square degrees.
            time_index: The step read from a temporal variable. Defaults to the last one.

        Returns:
            float: The summed area.

        Raises:
            CRSError: `unit` is given and the mesh has no CRS.
            KeyError: `variable_name` is not a variable of this mesh.
            ValueError: The variable is not located on the faces, or `unit` is not recognised.

        !!! note "Changed in 0.91.0"
            `variable_name`, `unit` and `time_index` are new (#1921). A call without them is
            unchanged.

        Examples:
            - Two unit squares, one of them a gap:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
                ...     node_y=np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 4, 3], [1, 2, 5, 4]]),
                ...     data={"depth": np.array([5.0, np.nan])},
                ...     epsg=32631,
                ... )
                >>> mesh.analysis.domain_area()
                2.0
                >>> mesh.analysis.domain_area("depth")
                1.0

                ```
            - A one-degree square, in degrees and then on the ground:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2, 3]]),
                ...     epsg=4326,
                ... )
                >>> mesh.analysis.domain_area()
                1.0
                >>> round(mesh.analysis.domain_area(unit="km2"), 1)
                12308.8

                ```

        See Also:
            count_domain_cells: The number of those faces rather than their area.
        """
        # Areas belong to faces; a 1D mesh has none (#1652).
        mesh = self._ds._require_mesh2d("domain_area")
        areas = mesh.face_areas if unit is None else self._face_ground_areas(unit)
        if variable_name is not None:
            areas = areas[
                self._faces_with_data("domain_area", variable_name, time_index)
            ]
        return float(areas.sum())

    def count_domain_cells(
        self, variable_name: str | None = None, *, time_index: int = -1
    ) -> int:
        """Number of faces in the mesh, or of the faces a variable holds data on.

        A face counts when it holds a value -- neither the no-data value nor NaN -- and is not
        dry in the variable's active mask.

        Args:
            variable_name: Count only the faces this variable holds data on. `None` (the
                default) counts every face.
            time_index: The step read from a temporal variable. Defaults to the last one.

        Returns:
            int: The number of faces.

        Raises:
            KeyError: `variable_name` is not a variable of this mesh.
            ValueError: The variable is not located on the faces.

        !!! warning "Changed in 0.91.0"
            A named variable's gaps are no longer counted, as on `Dataset` and `NetCDF`. Until
            then only the active mask was read, so a gap counted as data and a node variable
            was accepted (#1921).

        Examples:
            - Two faces, one of them a gap:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([5.0, np.nan])},
                ... )
                >>> mesh.analysis.count_domain_cells(), mesh.analysis.count_domain_cells("depth")
                (2, 1)

                ```

        See Also:
            domain_area: The area of those faces rather than their number.
        """
        # Counts the faces that hold data; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("count_domain_cells")
        if variable_name is None:
            count = int(mesh.n_face)
        else:
            held = self._faces_with_data(
                "count_domain_cells", variable_name, time_index
            )
            count = int(np.count_nonzero(held))
        return count

    def masked_values(self, variable_name: str) -> np.typing.NDArray:
        """The variable's values with both ``nodata`` **and** the active mask blanked to NaN.

        The **opt-in** counterpart of a bare ``.data`` read (issue #1331): dry elements (where
        :meth:`active_mask` is ``False``) become NaN on top of the usual ``nodata`` blanking,
        so a caller that wants "treat dry as missing" gets it explicitly — the values are
        never masked by default. Keeps the variable's full shape (every time step and layer),
        unlike the single-step :meth:`sample` / :meth:`weighted` path. When the variable has no
        mask the result is just the ``nodata``-blanked values.

        Args:
            variable_name: Name of the data variable.

        Returns:
            np.ndarray: The float64 values, dry and missing elements alike as NaN.

        Raises:
            KeyError: ``variable_name`` is not a data variable of this dataset.
            ValueError: The variable has no loaded data.

        Examples:
            - Dry elements become NaN, so a mean over the wet cells is straightforward:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> ds = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"depth": np.array([2.0, 4.0])},
                ... )
                >>> ds["depth"].active = np.array([True, False])
                >>> ds.analysis.masked_values("depth").tolist()
                [2.0, nan]
                >>> float(np.nanmean(ds.analysis.masked_values("depth")))
                2.0

                ```
        """
        return self._ds._masked_values_impl(variable_name)

    def laplace_interpolate(
        self,
        variable_name: str | None = None,
        *,
        use_weights: bool = True,
        direct_solve: bool = False,
    ) -> MeshDataset:
        """Fill the interior gaps by solving Laplace's equation over the mesh.

        The valid values are the boundary condition and each gap becomes the smooth solution
        between them — a better hole-filler than nearest when the field varies smoothly.

        Args:
            variable_name: The variable to fill, or ``None`` for the only one.
            use_weights: Weight the graph Laplacian by inverse distance. Defaults to True.
            direct_solve: Solve directly rather than iteratively. Defaults to False.

        Returns:
            MeshDataset: A new dataset with the interior gaps filled.
        """
        # The Laplace solve runs on the face- or node-adjacency graph the kernel builds from the
        # 2D connectivity; 1D support is a follow-up to #1652, so refuse a 1D mesh cleanly.
        mesh = self._ds._require_mesh2d("laplace_interpolate")
        var = self._ds._facade_variable("laplace_interpolate", variable_name)
        filled = _fill.laplace_interpolate(
            mesh,
            self._ds._gap_free(var),
            var.location,
            use_weights=use_weights,
            direct_solve=direct_solve,
        )
        return self._ds._rewrap(var, filled)

    def max(self, *, skipna: bool = True) -> MeshDataset:
        """Maximum over time of every temporal variable (thin wrapper over :meth:`reduce`).

        Args:
            skipna: Skip the declared no-data value and NaN. Defaults to True.

        Returns:
            MeshDataset: A new dataset; each temporal variable collapsed to its time maximum.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds.selection.reduce("max", skipna=skipna)

    def min(self, *, skipna: bool = True) -> MeshDataset:
        """Minimum over time of every temporal variable (thin wrapper over :meth:`reduce`).

        Args:
            skipna: Skip the declared no-data value and NaN. Defaults to True.

        Returns:
            MeshDataset: A new dataset; each temporal variable collapsed to its time minimum.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds.selection.reduce("min", skipna=skipna)

    def mean(self, *, skipna: bool = True) -> MeshDataset:
        """Mean over time of every temporal variable (thin wrapper over :meth:`reduce`).

        Args:
            skipna: Skip the declared no-data value and NaN. Defaults to True.

        Returns:
            MeshDataset: A new dataset; each temporal variable collapsed to its time mean.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds.selection.reduce("mean", skipna=skipna)

    def std(self, *, skipna: bool = True) -> MeshDataset:
        """Std-dev over time of every temporal variable (thin wrapper over :meth:`reduce`).

        Args:
            skipna: Skip the declared no-data value and NaN. Defaults to True.

        Returns:
            MeshDataset: A new dataset; each temporal variable collapsed to its time std.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds.selection.reduce("std", skipna=skipna)

    def sum(self, *, skipna: bool = True) -> MeshDataset:
        """Sum over time of every temporal variable (thin wrapper over :meth:`reduce`).

        Args:
            skipna: Skip the declared no-data value and NaN. Defaults to True.

        Returns:
            MeshDataset: A new dataset; each temporal variable collapsed to its time sum.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds.selection.reduce("sum", skipna=skipna)

    def var(self, *, skipna: bool = True) -> MeshDataset:
        """Variance over time of every temporal variable (thin wrapper over :meth:`reduce`).

        Args:
            skipna: Skip the declared no-data value and NaN. Defaults to True.

        Returns:
            MeshDataset: A new dataset; each temporal variable collapsed to its time variance.

        Raises:
            ValueError: No variable has a time dimension.
        """
        return self._ds.selection.reduce("var", skipna=skipna)

    def to_location(
        self, location: str, variable_name: str | None = None
    ) -> MeshDataset:
        """Remap a variable onto another facet of the mesh.

        Averages the values of the contributing elements, so a face field asked for on the
        nodes becomes each node's mean of the faces around it.

        Args:
            location: The facet to remap onto — ``"node"``, ``"edge"`` or ``"face"``.
            variable_name: The variable to remap, or ``None`` for the only one.

        Returns:
            MeshDataset: A new dataset whose variable sits on ``location``.

        Raises:
            ValueError: An unknown ``location``, or a remap the kernel does not offer.
        """
        # Remapping between facets averages over the faces around each node/edge; the kernels
        # are face-based, so a 1D mesh is refused until a native 1D remap lands (#1652).
        mesh = self._ds._require_mesh2d("to_location")
        var = self._ds._facade_variable("to_location", variable_name)
        remap = {"node": _graph.to_node, "edge": _graph.to_edge, "face": _graph.to_face}
        if location not in remap:
            raise ValueError(
                f"to_location: location must be one of {sorted(remap)}, got {location!r}."
            )
        if var.location == location:
            # Already there. The averaging kernels only accept the two *other* facets as a
            # source, so without this an identity remap failed with "source must be 'node' or
            # 'edge'" -- a confusing answer to a request that is trivially already satisfied.
            return self._ds._rebuild(dict(self._ds._data_variables))
        values = remap[location](
            mesh,
            self._ds._gap_free(var),
            source=var.location,
        )
        moved = var.with_data(np.asarray(values))
        moved.location = location
        # An element with no contributor (an orphan node, say) averages to NaN, so the remapped
        # variable has to declare NaN as its no-data value -- the same reasoning the regrid facade
        # already applies. Otherwise `to_file` writes those NaNs under the old `_FillValue`.
        # Through the same check `_rewrap` applies, rather than declared unconditionally.
        # `graph._average_over` answers float64 today, so NaN is always representable -- but a
        # future integer-preserving remap would reintroduce exactly the defect `_rewrap` guards.
        moved_values = np.asarray(moved.data)
        if _representable(float("nan"), moved_values.dtype):
            moved.nodata = float("nan")
        if moved.dimensions:
            # The element axis is the last dimension, by the mesh-variable invariant. Renaming it
            # to the new facet matters because a file-read variable carries real dimension names
            # and the xarray bridge prefers them: leaving the old facet's name on an axis that now
            # has the new facet's length makes the export fail on conflicting dimension sizes.
            mesh_name = self._ds.mesh_name
            moved.dimensions = moved.dimensions[:-1] + (
                f"{mesh_name}_n{location.capitalize()}s",
            )
        new_vars = dict(self._ds._data_variables)
        new_vars[var.name] = moved
        return self._ds._rebuild(new_vars)
