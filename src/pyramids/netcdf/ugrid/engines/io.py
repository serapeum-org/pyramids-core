"""I/O engine for :class:`~pyramids.netcdf.ugrid.dataset.MeshDataset` (`mesh.io`).

Owns the serialisation / hand-off-to-disk family -- writing the mesh out (`to_file` /
`to_bytes` / `to_zarr`), indexing a file on disk
(`to_kerchunk` / `combine_kerchunk`) and the bridges that turn it into a different data model
(`to_dataset` to a regular raster, `rasterize_like` onto an existing raster's grid, `burn`
of vector geometry onto the faces). It mirrors the raster `Dataset` / `NetCDFBase` write surface;
the flat `mesh.<name>` methods remain as deprecating facades that delegate here.

This is the last and most import-entangled of the mesh engines. `to_file` / `to_bytes` /
`to_dataset` lean on the module-level NetCDF writer plumbing in `ugrid.dataset`
(`write_ugrid_topology` / `write_ugrid_data_variable` / `_write_time_coordinate`, the `tempfile`
round trip, :class:`pyramids.dataset.Dataset` and `mesh_to_grid`), which this engine cannot import
without a cycle (`dataset` imports this engine for its `io` accessor), so each keeps its body on
:class:`MeshDataset` as a `_<name>_impl` method and this engine delegates to it. `to_zarr` /
`rasterize_like` / `burn` carry their body here, pulling what they need from
:mod:`~pyramids.netcdf.ugrid.interop_xarray`, :mod:`~pyramids.netcdf.ugrid.regrid` and
:mod:`~pyramids.netcdf.ugrid.vector_ops`, none of which imports `ugrid.dataset`; `burn` forwards
to the already-migrated `mesh.variables.with_variable` engine so it does not re-emit the variables
family's deprecation warning.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from pandas import DataFrame

from pyramids.base._bbox import Bbox
from pyramids.base._compute_backend import require_compute_backend
from pyramids.base._option_objects import resolve_options
from pyramids.base.crs import crs_spec
from pyramids.dataset._stac import mesh_to_stac_item
from pyramids.dataset.stac_options import ItemAsset, ItemTime
from pyramids.netcdf.ugrid import interop_xarray as _interop
from pyramids.netcdf.ugrid import regrid as _regrid
from pyramids.netcdf.ugrid import vector_ops as _vector_ops
from pyramids.netcdf.ugrid.engines._base import _MeshEngine

if TYPE_CHECKING:
    from pathlib import Path

    from pyramids.dataset import Dataset
    from pyramids.dataset.stac_options import Footprint
    from pyramids.netcdf.ugrid.branches import Network


def _refuse_classic_netcdf(path: str | Path) -> None:
    """Raise for a local file in the classic NetCDF format, which kerchunk cannot index.

    The backend reads the file with h5py, whose error for one is `file signature not found`. UGRID
    files are often classic, so the reason and the remedy are given instead. A URL is not probed.

    Args:
        path: The file about to be indexed.

    Raises:
        ValueError: The file starts with the classic signature, `CDF`.
    """
    # `os.path.isfile`, not `Path.is_file`: a long signed URL makes the latter raise on Linux.
    if os.path.isfile(path):
        with open(path, "rb") as stream:
            signature = stream.read(3)
        if signature == b"CDF":
            raise ValueError(
                f"kerchunk indexes NetCDF-4 (HDF5) files, and this is a classic NetCDF file: "
                f"{str(path)!r}. Read it with MeshDataset.read_file and write it with "
                f"mesh.io.to_file, which writes NetCDF-4, then index that."
            )


class _MeshIO(_MeshEngine):
    """Serialisation / hand-off ops for a mesh (``mesh.io``)."""

    __slots__ = ()

    def write_array(self, variable: str, array: np.ndarray) -> None:
        """Replace a variable's values in place.

        The mesh counterpart of `NetCDFBase.write_array`, which writes a block of pixels into a
        band. A mesh has no pixel grid, so there is no `top_left_corner`, `window` or `band` to
        target -- a variable's values are an element-indexed array, written whole.

        Args:
            variable: The data variable to write into.
            array: The replacement values, of the variable's current shape.

        Raises:
            KeyError: If the dataset carries no variable of that name.
            ValueError: If `array`'s shape does not match the variable's.

        Examples:
            - Two faces over two steps, replaced:

                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
                ...     data={"d": np.array([[1.0, 1.0], [2.0, 2.0]])},
                ...     data_locations={"d": "face"},
                ... )
                >>> mesh.io.write_array("d", np.array([[7.0, 7.0], [8.0, 8.0]]))
                >>> np.asarray(mesh["d"].data)[:, 0].tolist()
                [7.0, 8.0]

                ```
        """
        variables = self._ds._data_variables
        if variable not in variables:
            raise KeyError(
                f"write_array: the dataset carries no variable {variable!r}; it has "
                f"{sorted(variables)}."
            )
        var = variables[variable]
        current = np.asarray(var.data).shape
        incoming = np.asarray(array).shape
        if incoming != current:
            raise ValueError(
                f"write_array: variable {variable!r} has shape {current}, so the array must "
                f"match it; got {incoming}."
            )
        variables[variable] = var.with_data(np.asarray(array))

    def to_xyz(self, variable: str | None = None) -> DataFrame:
        """Each element's centre and value, one row per element per step.

        The mesh counterpart of `NetCDFBase.to_xyz`, which dumps a raster pixel-by-pixel as
        `x, y, value` rows. A mesh has no pixels, so the position of a row is its **element
        centre** -- a face's centroid, or a node's own coordinates -- and the frame carries the
        step index alongside, since a mesh variable is generally temporal.

        Args:
            variable: Which data variable to dump. Defaults to the only one, and is required
                when the dataset carries more than one.

        Returns:
            DataFrame: Columns `x`, `y`, `value`, and one index column per non-element axis --
            `time_index`, then `layer_index` for a layered variable. Gaps are included as NaN.

        Raises:
            ValueError: If the dataset has no data variable, or has several and none was
                named.

        Examples:
            - Two faces over two steps give four rows:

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
                >>> len(mesh.io.to_xyz())
                4

                ```
        """
        variables = self._ds._data_variables
        if not variables:
            raise ValueError("to_xyz: the dataset carries no data variable to dump.")
        if variable is None:
            if len(variables) > 1:
                raise ValueError(
                    f"to_xyz: the dataset carries {len(variables)} data variables "
                    f"({', '.join(sorted(variables))}), so one must be named."
                )
            variable = next(iter(variables))
        var = variables[variable]
        data = np.asarray(var.data, dtype="float64")
        # `_element_coords` answers an `(n_elements, 2)` TABLE OF ROWS, not a pair of arrays.
        # Destructuring it as `centre_x, centre_y` raised `too many values to unpack` for any
        # element count but two, and at two it silently read the table transposed -- which the
        # two-face fixture cannot detect, since its centroid table equals its own transpose.
        centres = np.asarray(self._ds._element_coords(var.location), dtype="float64")
        leading = data.shape[:-1] if data.ndim > 1 else (1,)
        flat = (
            data.reshape(-1, data.shape[-1]) if data.ndim > 1 else data.reshape(1, -1)
        )
        steps, elements = flat.shape
        columns: dict[str, Any] = {
            "x": np.tile(centres[:elements, 0], steps),
            "y": np.tile(centres[:elements, 1], steps),
        }
        # Every leading axis gets its OWN column. Flattening (time, layer, element) into one
        # counter and calling it `time_index` mislabelled it: on a 3-step 2-layer variable the
        # column ran 0..5 while there were only three steps.
        names = ["time_index", "layer_index"] + [
            f"axis{i}_index" for i in range(2, len(leading))
        ]
        for axis, size in enumerate(leading):
            repeats = int(np.prod(leading[axis + 1 :])) * elements
            columns[names[axis]] = np.tile(
                np.repeat(np.arange(size), repeats),
                steps * elements // (size * repeats),
            )
        columns["value"] = flat.reshape(-1)
        return DataFrame(columns)

    def to_file(
        self,
        path: str | Path,
        driver: str | None = None,
        *,
        network: Network | None = None,
        **options: Any,
    ) -> None:
        """Write the dataset to a file.

        Writes UGRID-compliant NetCDF by default: a topology variable, node coordinates,
        connectivity arrays, face/edge centres, data variables, and global attributes following
        the UGRID convention.

        With `driver`, writes through a registered third-party driver instead — 2DM, Selafin,
        PLY and others are writable. The output format is never inferred from the suffix, so
        `to_file("mesh.slf")` still writes NetCDF; name the driver to change that.

        Args:
            path: Output file path.
            driver: Name of a registered **mesh** driver to write with, as declared by the
                plugin providing it (see :func:`~pyramids.netcdf.ugrid.mesh_drivers`) — not a
                GDAL driver short name, which is what `driver` means elsewhere in pyramids.
                `None` (the default) writes UGRID NetCDF through the built-in writer, and
                the output format is never inferred from `path`'s suffix.
            network: Optional branch :class:`~pyramids.netcdf.ugrid.branches.Network` to write
                alongside a 1D discretisation, so the `network1d` branch layer and the
                `mesh1d` discretisation land in one file with the `coordinate_space` link
                (issue #1739). Valid only for a 1D dataset. It is also accepted alongside a
                `driver` naming the built-in writer (`"ugrid"` or `"netcdf"`, recognised
                after `.strip().lower()`, so a padded or differently cased spelling counts) --
                that name *is* this writer, so there is no contradiction to refuse. Only a
                third-party `driver`, which owns its own serialisation, is refused one
                (issue #1752).

                An explicit value wins; `None` (the default) falls back to the network the
                dataset itself carries, so `None` no longer means "write the discretisation
                alone" -- calling this with no `network` on a dataset whose
                :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.network` is set emits both
                topologies (issue #1752). :meth:`to_bytes` resolves it identically.
            **options: Format-specific settings for the driver, passed through uninterpreted
                (for example Selafin endianness, or PLY ascii versus binary). The built-in
                writer takes none, so passing any raises `TypeError` rather than dropping
                them silently -- both without a `driver` and with one naming that same
                writer (`"ugrid"` / `"netcdf"`).

        Raises:
            DriverNotExistError: If `driver` names a driver that is not installed.
            UnsupportedMeshFormatError: If the named driver cannot write a mesh.
            TypeError: If `options` are given without a `driver`; if `network` is paired
                with a `driver` naming a third-party driver instead of the built-in writer; or
                if a network -- passed here or carried on the dataset -- is paired with a mesh
                that is not 1D. The latter two are raised before the output is opened, so a
                refused write leaves no file behind.
            ValueError: If the built-in writer gets a mesh without nodes, such as the result of a
                crop that misses the mesh; a variable without time steps or layers; or variables
                that do not share one number of time steps. No file is created.
        """
        return self._ds._to_file_impl(path, driver, network=network, **options)

    def to_bytes(self) -> bytes:
        """Serialise the dataset to an in-memory UGRID NetCDF buffer.

        Writes through a temporary file because GDAL's NetCDF driver
        does not support `/vsimem/` for multidimensional creation.

        The in-memory counterpart of :meth:`to_file`, which it takes literally: there is no
        `network` argument here, but the branch layer the dataset carries on
        :attr:`~pyramids.netcdf.ugrid.dataset.MeshDataset.network` is resolved by the same rule
        `to_file` applies to its `network=None` default, so the two serialisers of one
        dataset emit the same topologies -- a 1D dataset carrying a network yields a buffer
        holding both `network1d` and `mesh1d` (issue #1752).

        Returns:
            bytes: The NetCDF file content, suitable for writing to
                cloud storage or embedding in a response payload.

        Raises:
            TypeError: The dataset carries a `network` while its mesh is not 1D. Raised
                before anything is written, by the resolution `to_file` shares, so the
                refusal reads identically whichever serialiser was called.
            ValueError: The dataset cannot be written, for the reasons `to_file` gives.

        See Also:
            to_file: Write directly to a file on disk, and the `network=` override of what
                this resolves implicitly.
            read_file: Class method that reads from a file path or
                byte buffer.
        """
        return self._ds._to_bytes_impl()

    def to_stac_item(
        self,
        item_id: str,
        *,
        asset_href: str,
        datetime: Any = None,
        start_datetime: Any = None,
        end_datetime: Any = None,
        asset_key: str = "data",
        asset_media_type: str | None = None,
        asset_roles: Sequence[str] = ("data",),
        footprint: Footprint | None = None,
        variable_name: str | None = None,
        time: ItemTime | None = None,
        asset: ItemAsset | None = None,
    ) -> dict[str, Any]:
        """Describe this mesh as a STAC Item: a GeoJSON feature a catalogue can hold.

        The mesh form of the raster `to_stac_item`. A mesh has no pixel grid, so the Item
        carries the `proj` CRS and box without a shape or transform, and no `raster:bands`.

        Args:
            item_id: The Item's id.
            asset_href: Where the mesh file can be read from.
            datetime: The Item's moment, as a `datetime` or an RFC 3339 string. When neither it
                nor a range is given, the mesh's own steps are used if they are dates, and the
                current time otherwise.
            start_datetime: Start of the range the Item covers.
            end_datetime: End of the range the Item covers.
            asset_key: Key of the data asset. Defaults to `"data"`.
            asset_media_type: Media type of the asset, e.g. `"application/x-netcdf"`.
            asset_roles: Roles of the asset. Defaults to `("data",)`.
            footprint: How the geometry is derived and rounded. `None` (the default) is the
                bounding rectangle; `Footprint(mode="data")` is the outline of the faces
                `variable_name` holds data on, at any of its steps, or the rectangle again,
                with a `RuntimeWarning`, when there are none or the mesh has no EPSG code. Its
                `band` and `max_samples` are for rasters, and an outline refuses them.
            variable_name: The variable `Footprint(mode="data")` outlines (default: the only
                one).
            time: `datetime`, `start_datetime` and `end_datetime` as one
                :class:`~pyramids.stac.ItemTime`, instead of the separate keywords.
            asset: `asset_key`, `asset_media_type` and `asset_roles` as one
                :class:`~pyramids.stac.ItemAsset`, instead of the separate keywords.

        Returns:
            dict: The STAC Item.

        Raises:
            KeyError: `Footprint(mode="data")` is asked for a variable the mesh does not have.
            ValueError: It is asked for a variable that is not on the faces, or for none by name
                when the mesh has several, or it sets `band` or `max_samples`. Also when `time` or
                `asset` was given next to one of the keywords it stands for.

        Examples:
            - A mesh with no dates, given one:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([5.0, 6.0, 6.0, 5.0]),
                ...     node_y=np.array([52.0, 52.0, 53.0, 53.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2, 3]]),
                ... )
                >>> item = mesh.io.to_stac_item(
                ...     "run-1", asset_href="run.nc", datetime="2020-01-01T00:00:00Z"
                ... )
                >>> item["bbox"], item["properties"]["proj:code"]
                ([5.0, 52.0, 6.0, 53.0], 'EPSG:4326')

                ```
        """
        return mesh_to_stac_item(
            self._ds,
            item_id,
            asset_href=asset_href,
            footprint=footprint,
            variable_name=variable_name,
            time=resolve_options(
                time,
                ItemTime,
                "time",
                datetime=datetime,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
            ),
            asset=resolve_options(
                asset,
                ItemAsset,
                "asset",
                prefix="asset_",
                asset_key=asset_key,
                asset_media_type=asset_media_type,
                asset_roles=asset_roles,
            ),
        )

    def to_dataset(
        self,
        variable_name: str,
        cell_size: float,
        method: str = "nearest",
        bounds: Bbox | None = None,
        epsg: int | None = None,
        nodata: float = -9999.0,
    ) -> Dataset:
        """Convert a mesh variable to a regular-grid Dataset.

        Interpolates mesh data onto a regular grid and returns a
        standard pyramids Dataset. This is the bridge between
        unstructured (UGRID) and structured (raster) worlds.

        Args:
            variable_name: Name of the data variable to rasterize.
            cell_size: Target grid cell size in coordinate units.
            method: Interpolation method ("nearest" or "linear").
            bounds: Target (xmin, ymin, xmax, ymax). Defaults to mesh bounds.
            epsg: Target EPSG code. Defaults to mesh CRS.
            nodata: No-data value for the output raster.

        Returns:
            pyramids Dataset with the interpolated data.

        Raises:
            KeyError: No variable is named `variable_name`.
            ValueError: The variable exists but holds no data (nothing was loaded and it
                carries no lazy loader), so there is nothing to interpolate. Or it has layers:
                select one first, with `selection.isel_layer`.

        Examples:
            - One layer of a variable that has two:
                ```python
                >>> import numpy as np
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.from_arrays(
                ...     node_x=np.array([0.0, 1.0, 1.0, 0.0]),
                ...     node_y=np.array([0.0, 0.0, 1.0, 1.0]),
                ...     face_node_connectivity=np.array([[0, 1, 2, 3]]),
                ...     data={"salinity": np.array([[30.0], [35.0]])},
                ... )
                >>> mesh["salinity"].dimensions = ("nLayers", "mesh2d_nFaces")
                >>> bottom = mesh.selection.isel_layer(1)
                >>> bottom.io.to_dataset("salinity", cell_size=0.5).io.read_array().tolist()
                [[35.0, 35.0], [35.0, 35.0]]

                ```
        """
        return self._ds._to_dataset_impl(
            variable_name,
            cell_size,
            method=method,
            bounds=bounds,
            epsg=epsg,
            nodata=nodata,
        )

    def to_zarr(self, store: Any, **kwargs: Any) -> Any:
        """Write the mesh and its variables to a zarr store, through xarray.

        Args:
            store: The zarr store (a path or a mapping).
            **kwargs: Passed to ``xarray.Dataset.to_zarr``.

        Returns:
            The value ``xarray.Dataset.to_zarr`` returns.

        Raises:
            OptionalPackageDoesNotExist: xarray or zarr is not installed.
        """
        # The zarr/xarray export is built around the face grid; refuse a 1D mesh cleanly (#1652).
        mesh = self._ds._require_mesh2d("writing a zarr store (to_zarr)")
        return _interop.to_zarr(
            mesh,
            self._ds._data_variables,
            store,
            mesh_name=self._ds.mesh_name,
            crs_wkt=self._ds.crs_wkt,
            **kwargs,
        )

    def to_kerchunk(
        self,
        output_path: str | Path,
        *,
        inline_threshold: int = 500,
        vlen_encode: str = "embed",
    ) -> dict:
        """Write a kerchunk JSON manifest for the file this mesh was read from.

        The manifest holds the byte range of every chunk, so a Zarr reader can open the file in
        pieces, from cloud storage for example, without converting it. It indexes the file on
        disk: a selection or an edit made in memory is not in it. Requires the `pyramids-lazy`
        backend.

        For a run opened from many files, use :meth:`combine_kerchunk`. A mesh computed from a lazy
        `open_mfdataset(chunks=...)` still names its first file, so only that one would be indexed.

        Args:
            output_path: Path where the manifest is written.
            inline_threshold: Chunks smaller than this many bytes are embedded in the manifest
                rather than referenced. Defaults to 500.
            vlen_encode: How variable-length strings are handled. Defaults to `"embed"`.

        Returns:
            dict: The manifest that was written.

        Raises:
            ValueError: The mesh was built in memory or joined from several files, so there is no
                one file to index; or its file is classic NetCDF, which has no HDF5 chunks.
            OptionalPackageDoesNotExist: `pyramids-lazy` is not installed.

        Examples:
            - Index one model result:

                ```python
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> mesh = MeshDataset.read_file("run_map.nc")  # doctest: +SKIP
                >>> manifest = mesh.io.to_kerchunk("run_map.json")  # doctest: +SKIP

                ```

        See Also:
            combine_kerchunk: One manifest over many files.
            to_zarr: A converted copy, holding what is in memory.
        """
        source = self._ds.file_name
        if source is None:
            raise ValueError(
                "to_kerchunk indexes the file a mesh was read from, and this mesh has no single "
                "one (`_file_name` is None). If it was joined from several files, index those with "
                "mesh.io.combine_kerchunk; otherwise write it with mesh.io.to_file and read that."
            )
        _refuse_classic_netcdf(source)
        return require_compute_backend().to_kerchunk(
            source,
            output_path,
            inline_threshold=inline_threshold,
            vlen_encode=vlen_encode,
        )

    @staticmethod
    def combine_kerchunk(
        paths: Sequence[str | Path],
        output_path: str | Path,
        *,
        concat_dims: Sequence[str] = ("time",),
        identical_dims: Sequence[str] = (),
        inline_threshold: int = 500,
    ) -> dict:
        """Write one kerchunk JSON manifest spanning many mesh files.

        The files must share one topology: variables along `concat_dims` are joined, and the
        rest, the mesh included, are taken from the first file. Only `paths` is read; the mesh
        this is called on plays no part. Requires the `pyramids-lazy` backend.

        Args:
            paths: The files, in the order to join them.
            output_path: Path where the manifest is written.
            concat_dims: The dimension to join along. Defaults to `("time",)`.
            identical_dims: Dimensions expected to match across the files. Defaults to none,
                since a mesh has no `lat` and `lon` axes.
            inline_threshold: Chunks smaller than this many bytes are embedded in the manifest
                rather than referenced. Defaults to 500.

        Returns:
            dict: The manifest that was written.

        Raises:
            ValueError: One of the files is classic NetCDF, which has no HDF5 chunks.
            OptionalPackageDoesNotExist: `pyramids-lazy` is not installed.

        Examples:
            - Join a month of daily results:

                ```python
                >>> from pyramids.netcdf.ugrid import MeshDataset
                >>> days = [f"day_{day:02d}.nc" for day in range(1, 31)]
                >>> mesh = MeshDataset.read_file(days[0])  # doctest: +SKIP
                >>> manifest = mesh.io.combine_kerchunk(days, "month.json")  # doctest: +SKIP

                ```

        See Also:
            to_kerchunk: The manifest of one file.
        """
        for path in paths:
            _refuse_classic_netcdf(path)
        return require_compute_backend().combine_kerchunk(
            paths,
            output_path,
            concat_dims=concat_dims,
            identical_dims=identical_dims,
            inline_threshold=inline_threshold,
        )

    def rasterize_like(
        self,
        reference: Any,
        variable_name: str | None = None,
        *,
        method: str = "nearest",
        nodata: float = -9999.0,
        max_distance: float | None = None,
    ) -> Any:
        """Interpolate a variable onto an existing raster's grid.

        Where :meth:`to_dataset` builds its own grid from a cell size, this snaps to the
        geotransform, shape and CRS of a raster you already have, so the result is
        co-registered with it.

        Args:
            reference: The raster whose grid to match (a pyramids `Dataset` / `NetCDFBase`).
            variable_name: The variable to interpolate, or `None` for the only one. The first step
                of a variable with time steps is taken.
            method: `"nearest"`, `"linear"` or `"idw"`. Defaults to `"nearest"`.
            nodata: The value for cells the mesh does not cover.
            max_distance: How far a `"nearest"` / `"idw"` sample may reach. `None` uses
                twice the longer of the reference's two cell edges. Defaults to `None`.

        Returns:
            Dataset: A raster on `reference`'s grid.

        Raises:
            ValueError: An unknown `method`, or the mesh declares a CRS while `reference`
                declares none to reproject into. Or the variable has layers: select one first, with
                `selection.isel_layer`.
        """
        # Rasterising samples the face field onto a grid; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d(
            "rasterising onto a reference grid (rasterize_like)"
        )
        var = self._ds._facade_variable("rasterize_like", variable_name)
        return _regrid.rasterize_like(
            mesh,
            self._ds._values_to_rasterise(var, "rasterize_like"),
            reference,
            location=var.location,
            method=method,
            nodata=nodata,
            source_epsg=crs_spec(self._ds.epsg, self._ds.crs_wkt),
            max_distance=max_distance,
        )

    def burn(
        self,
        geometry: Any,
        value: float,
        *,
        name: str = "burned",
        fill: float = float("nan"),
        all_touched: bool = True,
    ) -> Any:
        """Burn vector geometry onto the faces as a new variable.

        The mesh analogue of rasterising a vector layer: every face the geometry covers takes
        ``value``, the rest take ``fill``.

        Args:
            geometry: A shapely geometry, GeoDataFrame, FeatureCollection, or iterable of them.
                A frame that declares a CRS is reprojected to the mesh's; the items of an
                iterable are taken to be in the mesh CRS.
            value: The value burned into the covered faces.
            name: The new variable's name. Defaults to ``"burned"``.
            fill: The value for the faces the geometry misses. Defaults to NaN.
            all_touched: Burn every face the geometry touches, rather than only those whose
                centroid falls inside. Defaults to True.

        Returns:
            MeshDataset: A new dataset carrying the burned variable.
        """
        # Burning marks the faces a geometry covers; a 1D mesh has no faces (#1652).
        mesh = self._ds._require_mesh2d("burning geometry onto faces (burn)")
        values = _vector_ops.burn(
            mesh,
            _vector_ops.in_mesh_crs(geometry, self._ds.crs),
            value,
            fill=fill,
            all_touched=all_touched,
        )
        # Declare the fill as no-data only when it is NaN. A NaN fill means "untouched", so
        # naming it is what makes an untouched face distinguishable once written. An explicit
        # numeric fill is a value the caller chose, not a sentinel: `burn(geom, 1.0, fill=0.0)`
        # is the 0/1 mask idiom, and declaring 0.0 as missing made `dropna` and every `skipna`
        # reduction discard the unburned faces.
        burned = np.asarray(values)
        declared = float(fill) if np.isnan(fill) else None
        return self._ds.variables.with_variable(
            name, burned, location="face", nodata=declared
        )
