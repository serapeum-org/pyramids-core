"""Mesh-native analysis: point extraction, random sampling, contouring.

Module-level functions taking :class:`~pyramids.netcdf.ugrid.mesh.Mesh2d`
plus plain arrays — no dataset import, keeping the import graph acyclic.
Same contract as ``fill.py``, ``graph.py``, ``vector_ops.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import LineString

from pyramids.base._optional_deps import require_optional
from pyramids.netcdf.ugrid.mesh import Mesh2d
from pyramids.netcdf.ugrid.spatial import MeshSpatialIndex

#: Contouring borrows matplotlib's triangulation code. It draws nothing, so cleopatra is not needed.
_MATPLOTLIB_HINT = (
    "Contouring a mesh uses matplotlib. Install with one of:\n"
    "  - PyPI:        pip install 'pyramids-core[viz]'\n"
    "  - conda-forge: conda install -c conda-forge matplotlib-base"
)


def extract_points(
    mesh: Mesh2d,
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    location: str = "face",
) -> np.ndarray:
    """Sample variable values at arbitrary coordinates.

    Args:
        mesh: The mesh topology.
        values: Variable data (``(n_elements,)`` or ``(n_time, n_elements)``).
        x: Query x-coordinates.
        y: Query y-coordinates.
        location: ``"face"`` (point-in-face) or ``"node"`` (nearest node).

    Returns:
        Extracted values — shape ``(n_points,)`` or ``(n_time, n_points)``.
        Points outside the mesh get ``NaN``.

    Raises:
        ValueError: If *location* is not ``"face"`` or ``"node"``.

    Examples:
        - Sample face values at a query point inside the first triangle:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
            >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
            >>> from pyramids.netcdf.ugrid.analysis import extract_points
            >>> fnc = Connectivity(
            ...     np.array([[0, 1, 2], [1, 3, 2]]),
            ...     -1, "face_node_connectivity", 0,
            ... )
            >>> mesh = Mesh2d(
            ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=fnc,
            ... )
            >>> values = np.array([10.0, 20.0])
            >>> extract_points(mesh, values, np.array([0.3]), np.array([0.3]))
            array([10.])

            ```
        - Points outside the mesh return NaN:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
            >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
            >>> from pyramids.netcdf.ugrid.analysis import extract_points
            >>> fnc = Connectivity(
            ...     np.array([[0, 1, 2], [1, 3, 2]]),
            ...     -1, "face_node_connectivity", 0,
            ... )
            >>> mesh = Mesh2d(
            ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=fnc,
            ... )
            >>> extract_points(
            ...     mesh, np.array([10.0, 20.0]),
            ...     np.array([5.0]), np.array([5.0]),
            ... )
            array([nan])

            ```

    See Also:
        sample_random: Draw spatially random samples instead of
            querying specific coordinates.

    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    idx = MeshSpatialIndex(mesh)

    if location == "face":
        element_ids = idx.locate_faces(x, y)
        outside = element_ids < 0
        safe_ids = np.where(outside, 0, element_ids)
        result = values[..., safe_ids].astype(float)
        result[..., outside] = np.nan
    elif location == "node":
        element_ids = idx.locate_nearest_node(x, y).ravel()
        result = values[..., element_ids].astype(float)
    else:
        raise ValueError(f"location must be 'face' or 'node', got {location!r}")
    return result


def sample_random(
    mesh: Mesh2d,
    values: np.ndarray,
    n: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw *n* spatially random samples from the mesh domain.

    Uses rejection sampling within the mesh bounding box, keeping only
    points that fall inside a mesh face.

    Args:
        mesh: The mesh topology.
        values: Variable data (``(n_elements,)`` or ``(n_time, n_elements)``).
        n: Number of samples to draw.
        seed: RNG seed for reproducibility.

    Returns:
        ``(x, y, sampled_values)`` — arrays of length *n*.

    Raises:
        ValueError: If *n* < 1.
        RuntimeError: If rejection sampling cannot collect *n* points
            after 100 batches (the mesh domain may be degenerate or
            extremely sparse relative to its bounding box).

    Examples:
        - Draw three random samples with a fixed seed:
            ```python
            >>> import numpy as np
            >>> from pyramids.netcdf.ugrid.connectivity import Connectivity
            >>> from pyramids.netcdf.ugrid.mesh import Mesh2d
            >>> from pyramids.netcdf.ugrid.analysis import sample_random
            >>> fnc = Connectivity(
            ...     np.array([[0, 1, 2], [1, 3, 2]]),
            ...     -1, "face_node_connectivity", 0,
            ... )
            >>> mesh = Mesh2d(
            ...     node_x=np.array([0.0, 1.0, 0.5, 1.5]),
            ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
            ...     face_node_connectivity=fnc,
            ... )
            >>> values = np.array([10.0, 20.0])
            >>> x, y, sampled = sample_random(mesh, values, 3, seed=42)
            >>> x.shape
            (3,)
            >>> sampled.shape
            (3,)

            ```

    See Also:
        extract_points: Sample at specific coordinates rather than
            random ones.

    """
    if n < 1:
        raise ValueError(f"`n` must be >= 1, got {n}.")
    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = mesh.bounds
    idx = MeshSpatialIndex(mesh)

    collected_x: list[float] = []
    collected_y: list[float] = []
    collected_ids: list[int] = []
    max_iters = 100

    iterations = 0
    while len(collected_x) < n:
        iterations += 1
        if iterations > max_iters:
            raise RuntimeError(
                f"sample_random failed to collect {n} samples after "
                f"{max_iters} batches — the mesh domain may be "
                f"degenerate or extremely sparse relative to its "
                f"bounding box."
            )
        batch = max(n * 3, 256)
        cx = rng.uniform(xmin, xmax, batch)
        cy = rng.uniform(ymin, ymax, batch)
        face_ids = idx.locate_faces(cx, cy)
        inside = face_ids >= 0
        cx, cy = cx[inside], cy[inside]
        face_ids = face_ids[inside]
        needed = n - len(collected_x)
        collected_x.extend(cx[:needed].tolist())
        collected_y.extend(cy[:needed].tolist())
        collected_ids.extend(face_ids[:needed].tolist())

    sx = np.array(collected_x[:n])
    sy = np.array(collected_y[:n])
    ids = np.array(collected_ids[:n], dtype=np.intp)
    sampled = values[..., ids].astype(float)
    return sx, sy, sampled


def _triangulated(
    mesh: Mesh2d, values: np.ndarray, location: str
) -> tuple[Any, np.ndarray]:
    """The mesh as a matplotlib triangulation with one value per node, gaps masked out.

    Args:
        mesh: The mesh topology.
        values: One value per element, a gap as NaN.
        location: `"face"`, whose values are averaged onto the nodes, or `"node"`.

    Returns:
        tuple: The triangulation, with every triangle that touches a gap masked, and the node
        values.

    Raises:
        ValueError: Every triangle touches a gap, so there is nothing to contour.
        OptionalPackageDoesNotExist: matplotlib is not installed.
    """
    mtri = require_optional("matplotlib.tri", _MATPLOTLIB_HINT, return_module=True)
    triangles = mesh.fan_triangles
    if location == "face":
        # Fans are laid out face after face, each face of `k` nodes giving `k - 2` triangles.
        per_face = np.maximum(mesh.face_node_connectivity.nodes_per_element() - 2, 0)
        gap = np.isnan(values)
        masked = np.repeat(gap, per_face)
        node_values = _face_values_to_nodes(mesh, values, skip_gaps=True)
    else:
        node_values = np.asarray(values, dtype="float64")
        masked = np.isnan(node_values)[triangles].any(axis=1)
    if masked.all():
        raise ValueError("contour: the variable holds no data to contour.")
    triangulation = mtri.Triangulation(mesh.node_x, mesh.node_y, triangles)
    triangulation.set_mask(masked)
    # A masked triangle is skipped, but matplotlib still refuses a non-finite node value.
    return triangulation, np.where(np.isnan(node_values), 0.0, node_values)


def _contour_axes() -> Any:
    """Axes to compute contours on.

    The figure is made directly, not through pyplot: `plt.subplots()` opens a window under an
    interactive backend, which is what a script gets by default.
    """
    figure = require_optional("matplotlib.figure", _MATPLOTLIB_HINT, return_module=True)
    return figure.Figure().subplots()


def contour_levels(
    values: np.ndarray, interval: float, base: float, *, around: bool = False
) -> np.ndarray:
    """The regularly spaced levels a variable's values cross.

    Args:
        values: The data array, a gap as NaN.
        interval: The spacing between levels.
        base: The level the spacing is anchored to.
        around: Add the level below the smallest value and the one above the largest, so bands
            between the levels cover every value.

    Returns:
        np.ndarray: The levels, ascending.

    Raises:
        ValueError: `interval` is not positive.

    Examples:
        >>> import numpy as np
        >>> contour_levels(np.array([1.0, 9.0]), 2.0, 0.0).tolist()
        [2.0, 4.0, 6.0, 8.0]
        >>> contour_levels(np.array([1.0, 9.0]), 2.0, 0.0, around=True).tolist()
        [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    """
    if interval <= 0:
        raise ValueError(f"interval must be positive, got {interval!r}.")
    low = (np.nanmin(values) - base) / interval
    high = (np.nanmax(values) - base) / interval
    if around:
        first, last = np.floor(low), np.ceil(high)
        last = max(last, first + 1)
    else:
        first, last = np.ceil(low), np.floor(high)
    return np.asarray(base + interval * np.arange(first, last + 1), dtype="float64")


def contour_lines(
    mesh: Mesh2d,
    values: np.ndarray,
    levels: Any = None,
    location: str = "face",
    crs: Any = None,
    attribute: str = "level",
) -> Any:
    """Generate contour lines from mesh data via tricontour.

    Args:
        mesh: The mesh topology.
        values: 1-D variable data (one value per element), a gap as NaN.
        levels: Contour levels (int for count, array for explicit).
        location: `"face"` or `"node"`.
        crs: CRS to stamp on the result. The caller (`mesh.vector.contour`) passes the
            dataset's own CRS, so the single owner of the dataset's coordinate system is the
            dataset -- geometry exports no longer depend on the mesh carrying a duplicate
            copy (D4). Falls back to `mesh.crs` when not given, for a direct caller.
        attribute: The column holding each line's level.

    Returns:
        GeoDataFrame: Contour lines with their level in the `attribute` column.

    Raises:
        OptionalPackageDoesNotExist: matplotlib is not installed.
    """
    triangulation, node_values = _triangulated(mesh, values, location)
    if levels is None:
        levels = 10
    cs = _contour_axes().tricontour(triangulation, node_values, levels)

    geometries = []
    level_values = []
    for level_val, segs in zip(cs.levels, cs.allsegs):
        for seg in segs:
            if len(seg) >= 2:
                geometries.append(LineString(seg))
                level_values.append(float(level_val))

    result = gpd.GeoDataFrame(
        {attribute: level_values},
        geometry=geometries,
        crs=crs if crs is not None else mesh.crs,
    )
    return result


def _filled_polygons(rings: Iterable[Any]) -> list[Any]:
    """Assemble one contour band's rings into polygons with their holes.

    The contouring code winds an outline one way and a hole the other, so the direction of a
    ring says which it is. A hole belongs to the smallest outline around it. Rings may touch,
    which is why they are not simply handed to a polygonizer: it loses the ones that do.

    Args:
        rings: Closed `(n, 2)` coordinate rings.

    Returns:
        list: One polygon per separate patch.
    """
    rings = [ring for ring in rings if len(ring) > 3]
    outlines = [ring for ring in rings if shapely.is_ccw(shapely.linearrings(ring))]
    holes = [ring for ring in rings if not shapely.is_ccw(shapely.linearrings(ring))]
    inside: list[list[np.ndarray]] = [[] for _ in outlines]
    if holes and outlines:
        shells = shapely.make_valid(
            np.array([shapely.Polygon(ring) for ring in outlines], dtype=object)
        )
        cuts = np.array([shapely.Polygon(ring) for ring in holes], dtype=object)
        shell_areas, cut_areas = shapely.area(shells), shapely.area(cuts)
        cut, shell = shapely.STRtree(shells).query(
            shapely.point_on_surface(cuts), predicate="intersects"
        )
        for index, ring in enumerate(holes):
            # Larger than the hole, or an island standing in it would be taken for its outline.
            around = shell[(cut == index) & (shell_areas[shell] > cut_areas[index])]
            if around.size:
                inside[around[np.argmin(shell_areas[around])]].append(ring)
    patches: list[Any] = []
    for outline, cut in zip(outlines, inside):
        patch = shapely.make_valid(shapely.Polygon(outline, cut))
        patches.extend(
            part for part in shapely.get_parts(patch) if part.geom_type == "Polygon"
        )
    return patches


def contour_bands(
    mesh: Mesh2d,
    values: np.ndarray,
    levels: Any = None,
    location: str = "face",
    crs: Any = None,
    attribute: str = "level",
) -> Any:
    """Generate the filled polygons between successive contour levels.

    Args:
        mesh: The mesh topology.
        values: 1-D variable data (one value per element), a gap as NaN.
        levels: Contour levels (int for count, array for explicit).
        location: `"face"` or `"node"`.
        crs: CRS to stamp on the result; `mesh.crs` when not given.
        attribute: The stem of the two columns holding each polygon's bounds.

    Returns:
        GeoDataFrame: One polygon per separate patch, with its band in `<attribute>_min` and
        `<attribute>_max`.

    Raises:
        OptionalPackageDoesNotExist: matplotlib is not installed.
    """
    triangulation, node_values = _triangulated(mesh, values, location)
    levels = 10 if levels is None else levels
    cs = _contour_axes().tricontourf(triangulation, node_values, levels)
    edges = list(cs.levels)
    paths = cs.get_paths()

    geometries, lower, upper = [], [], []
    for low, high, path in zip(edges[:-1], edges[1:], paths):
        for part in _filled_polygons(path.to_polygons(closed_only=True)):
            geometries.append(part)
            lower.append(float(low))
            upper.append(float(high))
    return gpd.GeoDataFrame(
        {f"{attribute}_min": lower, f"{attribute}_max": upper},
        geometry=geometries,
        crs=crs if crs is not None else mesh.crs,
    )


def _face_values_to_nodes(
    mesh: Mesh2d, face_values: np.ndarray, *, skip_gaps: bool = False
) -> np.ndarray:
    """Average face values to nodes for tricontour input.

    Args:
        mesh: The mesh topology.
        face_values: One value per face, a gap as NaN.
        skip_gaps: Average only the faces that hold a value. By default a gap makes every node
            of its face NaN, which is how the terrain derivatives blank the faces beside it.

    Returns:
        np.ndarray: One value per node; a node on no contributing face reads 0.
    """
    node_sums = np.zeros(mesh.n_node, dtype=float)
    node_counts = np.zeros(mesh.n_node, dtype=float)
    fnc = mesh.face_node_connectivity
    masked = fnc.as_masked()
    valid = ~np.ma.getmaskarray(masked)
    if skip_gaps:
        valid &= ~np.isnan(np.asarray(face_values, dtype=float))[:, None]

    rows, cols = np.nonzero(valid)
    node_ids = masked.data[rows, cols]
    np.add.at(node_sums, node_ids, face_values[rows])
    np.add.at(node_counts, node_ids, 1.0)

    node_counts[node_counts == 0] = 1.0
    return node_sums / node_counts


def plot_histogram(
    values: np.ndarray,
    nodata: Any = None,
    bins: int = 15,
    ax: Any = None,
    **kwargs: Any,
) -> Any:
    """Plot a variable's value distribution as a histogram.

    Delegates to cleopatra's ``HistogramGlyph``.

    Args:
        values: The flat data array.
        nodata: No-data sentinel to exclude.
        bins: Number of histogram bins.
        ax: Existing matplotlib axes to draw into.
        **kwargs: Forwarded to ``HistogramGlyph``.

    Returns:
        ``(fig, ax, hist)`` from ``HistogramGlyph.histogram``.

    Raises:
        ValueError: If all values are NaN / nodata and nothing
            remains to histogram.

    See Also:
        contour_lines: Spatial contour extraction from the same
            mesh variable.
    """
    from pyramids.base._optional_deps import (
        require_cleopatra,
    )

    require_cleopatra()
    from cleopatra.glyphs.stats.histogram_glyph import HistogramGlyph

    valid = valid_samples(values, nodata)
    glyph = HistogramGlyph(valid, ax=ax, **HistogramGlyph.filter_kwargs(kwargs))
    result = glyph.histogram(bins=bins)
    return result


def valid_samples(values: np.ndarray, nodata: Any = None) -> np.ndarray:
    """The flat array of values that are neither NaN nor the declared no-data sentinel.

    Factored out of :func:`plot_histogram` so the numbers :func:`histogram` reports and the
    bars :func:`plot_histogram` draws are derived from the **same** samples and cannot
    disagree (issue #1375).

    Args:
        values: The data array, of any shape.
        nodata: No-data sentinel to exclude, or ``None``.

    Returns:
        np.ndarray: The 1-D array of valid samples.

    Raises:
        ValueError: Nothing survives the masking, so there is no distribution to describe.
    """
    flat = np.asarray(values).ravel()
    mask = np.ones(flat.shape, dtype=bool)
    if np.issubdtype(flat.dtype, np.floating):
        mask &= ~np.isnan(flat)
    if nodata is not None and not (
        np.issubdtype(flat.dtype, np.floating) and np.isnan(nodata)
    ):
        mask &= flat != nodata
    valid = flat[mask]
    if valid.size == 0:
        raise ValueError("No valid samples to histogram after masking nodata / NaN.")
    return valid


def histogram(
    values: np.ndarray,
    nodata: Any = None,
    bins: int = 256,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    include_out_of_range: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The histogram of a variable's values as data, rather than as a picture.

    The mesh counterpart of the raster ``get_histogram``. :func:`plot_histogram` could already
    draw the distribution but gave no way to obtain it; both now mask through
    :func:`valid_samples`, so the counts here describe exactly the samples the bars show.

    Args:
        values: The data array, of any shape.
        nodata: No-data sentinel to exclude, or ``None``.
        bins: Number of equal-width bins. Defaults to 256, as the raster version does.
        min_value: Low end of the binned range, or `None` for the smallest value.
        max_value: High end of the binned range, or `None` for the largest value.
        include_out_of_range: Count the values outside the range in the first and last bins.

    Returns:
        tuple: ``(counts, edges)`` -- the per-bin counts and the ``bins + 1`` bin edges, in the
        variable's own units.

    Raises:
        ValueError: Nothing survives the no-data masking, or the range is upside down.
    """
    valid = valid_samples(values, nodata)
    low = valid.min() if min_value is None else min_value
    high = valid.max() if max_value is None else max_value
    if low > high:
        raise ValueError(f"histogram: the range runs from {low} down to {high}.")
    if include_out_of_range:
        valid = np.clip(valid, low, high)
    counts, edges = np.histogram(valid, bins=bins, range=(low, high))
    return counts, edges
