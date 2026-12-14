"""Tests for the label-indexed (non-gridded) NetCDFBase/Zarr reader (GDAL multidim).

Builds a tiny ``feature_id x time`` streamflow store — the shape of an NWM
``channel_rt`` table — and checks :class:`LabeledDataset` opens it through GDAL's
multidimensional API (no third-party array engine) and exposes its dims, coords,
and variables without forcing a raster interpretation.

The NetCDF fixtures are written with GDAL's own multidimensional API (see
`_write_streamflow`), so the tests of this GDAL reader need no third-party array
engine to produce their input and the module is marked `core` (#1798). Only the
Zarr fixtures still go through xarray, and those few tests carry the markers for it.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import cftime
import numpy as np
import pandas as pd
import pytest
from osgeo import gdal

from pyramids.base._errors import OptionalPackageDoesNotExist
from pyramids.base._gdal_caps import supports_zarr_v3_strings
from pyramids.base.remote import _strip_container_prefix
from pyramids.netcdf import LabeledDataset
from pyramids.netcdf import labeled as labeled_mod
from pyramids.netcdf.labeled import _is_remote_url, _is_zarr_store

pytestmark = pytest.mark.core

N_TIME, N_FEAT = 4, 3


FEATURE_ID = np.array([101, 202, 303], dtype="int64")
GAGE_ID = ["01010000", "01010500", "01011000"]
LATITUDE = np.array([40.0, 41.0, 42.0], "f8")
LONGITUDE = np.array([-75.0, -76.0, -77.0], "f8")
STREAMFLOW = np.arange(N_TIME * N_FEAT, dtype="f4").reshape(N_TIME, N_FEAT)
#: The `time` encoding the fixture writes, decoded back by `LabeledDataset` to the four
#: consecutive days the selection tests slice on.
TIME_UNITS = "days since 2010-06-01"


def _write_streamflow(
    path: Path,
    *,
    extra_coords: dict[str, tuple[tuple[str, ...], np.ndarray]] | None = None,
    lat_name: str = "latitude",
    lon_name: str = "longitude",
) -> Path:
    """Write the `(time, feature_id)` streamflow store with GDAL's multidimensional API.

    Written through GDAL rather than the optional interop engine (#1798) so the tests of this
    GDAL reader no longer need xarray installed to produce their own input. Verified
    indistinguishable from the xarray-written file as `LabeledDataset` reads it:
    `to_dataframe()` compares equal with `assert_frame_equal` -- same column order, same
    dtypes, same values -- which needs two details that are easy to get wrong:

    * `gage_id` is declared immediately after `time`, because the reader surfaces coordinates
      in declaration order and xarray happened to write it there;
    * `feature_id` is written `Int32`, because xarray's netCDF writer narrows an `int64`
      coordinate that fits, and a test reading its dtype would otherwise see `int64`.

    Args:
        path: Where to write the `.nc` file.
        extra_coords: Extra coordinates as `{name: (dimension_names, values)}`, added to the
            variable's `coordinates` attribute so the reader claims them.
        lat_name: Name to write the latitude coordinate under.
        lon_name: Name to write the longitude coordinate under.

    Returns:
        Path: `path`, for convenience.
    """
    dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
    root = dataset.GetRootGroup()
    time_dim = root.CreateDimension("time", None, None, N_TIME)
    feature_dim = root.CreateDimension("feature_id", None, None, N_FEAT)
    f64 = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    text = gdal.ExtendedDataType.CreateString()
    dims = {"time": time_dim, "feature_id": feature_dim}

    time_array = root.CreateMDArray("time", [time_dim], f64)
    time_array.Write(np.arange(N_TIME, dtype="f8"))
    for key, value in (("units", TIME_UNITS), ("calendar", "standard")):
        attribute = time_array.CreateAttribute(key, [], text)
        attribute.Write(value)
        del attribute

    gage = root.CreateMDArray("gage_id", [feature_dim], text)
    gage.Write(GAGE_ID)

    feature = root.CreateMDArray(
        "feature_id", [feature_dim], gdal.ExtendedDataType.Create(gdal.GDT_Int32)
    )
    feature.Write(FEATURE_ID.astype("int32"))

    named = [lat_name, lon_name, "gage_id"]
    for name, source in ((lat_name, LATITUDE), (lon_name, LONGITUDE)):
        root.CreateMDArray(name, [feature_dim], f64).Write(source)

    for name, (dim_names, source) in (extra_coords or {}).items():
        root.CreateMDArray(name, [dims[d] for d in dim_names], f64).Write(
            np.asarray(source, dtype="f8")
        )
        named.append(name)

    data = root.CreateMDArray(
        "streamflow",
        [time_dim, feature_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Float32),
    )
    data.Write(STREAMFLOW)
    attribute = data.CreateAttribute("coordinates", [], text)
    attribute.Write(" ".join(named))
    del attribute

    dataset.Close()
    return path


@pytest.fixture
def nc_store(tmp_path: Path) -> Path:
    """Write the streamflow store to a NetCDF file."""
    return _write_streamflow(tmp_path / "channel_rt.nc")


def _write_zarr_v3(path: Path) -> Path:
    """Hand-build the streamflow store as Zarr v3, with `json` and `numpy` alone.

    A Zarr v3 store is metadata plus chunk bytes on disk, so it needs no Zarr library to
    produce (#1798). That matters here because this fixture's POINT is the string encoding:
    `gage_id` is written `fixed_length_utf32` with `length_bytes: 32`, which is exactly the
    data type GDAL gained support for in 3.13 (OSGeo/gdal#13782) and what the tests below
    exist to pin.

    One deliberate difference from what `.to_zarr` emits: the codec chain is `bytes` only,
    where xarray adds `zstd`. The compressor is not the subject -- the data type is -- and a
    `zstd` chunk could not be written without a compressor that the whole 3.11-3.15 matrix
    has (`compression.zstd` is 3.14+). Verified that GDAL reads this store with no warning
    and returns the strings verbatim.

    Args:
        path: Destination `.zarr` directory.

    Returns:
        Path: `path`.
    """
    codecs = [{"name": "bytes", "configuration": {"endian": "little"}}]

    def write_array(
        name, values, data_type, dimension_names, fill_value, attributes=None
    ):
        """Write one v3 array: its `zarr.json` and its single chunk."""
        directory = path / name
        (directory / "c").mkdir(parents=True, exist_ok=True)
        (directory / "zarr.json").write_text(
            json.dumps(
                {
                    "zarr_format": 3,
                    "node_type": "array",
                    "shape": list(values.shape),
                    "data_type": data_type,
                    "chunk_grid": {
                        "name": "regular",
                        "configuration": {"chunk_shape": list(values.shape)},
                    },
                    "chunk_key_encoding": {
                        "name": "default",
                        "configuration": {"separator": "/"},
                    },
                    "fill_value": fill_value,
                    "codecs": codecs,
                    "attributes": attributes or {},
                    "dimension_names": list(dimension_names),
                }
            ),
            encoding="utf-8",
        )
        chunk = directory / "c" / "/".join("0" for _ in values.shape)
        chunk.parent.mkdir(parents=True, exist_ok=True)
        chunk.write_bytes(values.tobytes())

    path.mkdir(parents=True, exist_ok=True)
    (path / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}}),
        encoding="utf-8",
    )
    write_array(
        "gage_id",
        np.array(GAGE_ID, dtype="<U8"),
        {"name": "fixed_length_utf32", "configuration": {"length_bytes": 32}},
        ["feature_id"],
        "",
    )
    write_array("feature_id", FEATURE_ID.astype("<i8"), "int64", ["feature_id"], 0)
    write_array("time", np.arange(N_TIME, dtype="<f8"), "float64", ["time"], 0.0)
    write_array(
        "streamflow",
        STREAMFLOW.astype("<f4"),
        "float32",
        ["time", "feature_id"],
        0.0,
        {"coordinates": "gage_id"},
    )
    return path


@pytest.fixture
def zarr_store(tmp_path: Path) -> Path:
    """Write the streamflow store to a Zarr v2 store, through GDAL.

    Written with GDAL rather than `.to_zarr` (#1798), which needs neither xarray nor the `zarr`
    library -- GDAL has its own Zarr driver both ways. The one detail that makes it possible is
    the string type: `CreateString()` is refused ("String arrays of unlimited size are not
    supported"), while the fixed-width `CreateString(8)` writes `gage_id` and reads it back
    verbatim. v2 because that is what the readers under test expect; the v3 encoding xarray
    emits is a separate subject, pinned by `test_zarr_v3_string_coord_is_read`.
    """
    path = tmp_path / "channel_rt.zarr"
    dataset = gdal.GetDriverByName("Zarr").CreateMultiDimensional(
        str(path), options=["FORMAT=ZARR_V2"]
    )
    root = dataset.GetRootGroup()
    f64 = gdal.ExtendedDataType.Create(gdal.GDT_Float64)
    text = gdal.ExtendedDataType.CreateString()
    time_dim = root.CreateDimension("time", None, None, N_TIME)
    feature_dim = root.CreateDimension("feature_id", None, None, N_FEAT)

    time_array = root.CreateMDArray("time", [time_dim], f64)
    time_array.Write(np.arange(N_TIME, dtype="f8"))
    for key, value in (("units", TIME_UNITS), ("calendar", "standard")):
        attribute = time_array.CreateAttribute(key, [], text)
        attribute.Write(value)
        del attribute

    root.CreateMDArray(
        "gage_id", [feature_dim], gdal.ExtendedDataType.CreateString(8)
    ).Write(GAGE_ID)
    root.CreateMDArray(
        "feature_id", [feature_dim], gdal.ExtendedDataType.Create(gdal.GDT_Int32)
    ).Write(FEATURE_ID.astype("int32"))
    root.CreateMDArray("latitude", [feature_dim], f64).Write(LATITUDE)
    root.CreateMDArray("longitude", [feature_dim], f64).Write(LONGITUDE)

    data = root.CreateMDArray(
        "streamflow",
        [time_dim, feature_dim],
        gdal.ExtendedDataType.Create(gdal.GDT_Float32),
    )
    data.Write(STREAMFLOW)
    attribute = data.CreateAttribute("coordinates", [], text)
    attribute.Write("latitude longitude gage_id")
    del attribute

    del data, time_array, feature_dim, time_dim, root
    dataset.Close()
    return path


class TestLabeledDatasetRead:
    """Open a label-indexed store and expose its structure."""

    def test_netcdf_exposes_dims_coords_variables(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        assert store.sizes == {"time": N_TIME, "feature_id": N_FEAT}
        assert "feature_id" in store.coordinate_names
        assert "gage_id" in store.coordinate_names
        assert store.variable_names == ["streamflow"]

    def test_zarr_exposes_dims_coords_variables(self, zarr_store: Path):
        store = LabeledDataset.read_file(zarr_store)
        assert store.sizes == {"time": N_TIME, "feature_id": N_FEAT}
        assert "feature_id" in store.coordinate_names
        assert store.variable_names == ["streamflow"]

    def test_isel_positional_slice_keeps_dim(self, nc_store: Path):
        """`isel` selects by integer position; a slice keeps the dimension."""
        store = LabeledDataset.read_file(nc_store)
        sub = store.isel(time=slice(0, 2))
        assert sub.sizes["time"] == 2
        assert sub.sizes["feature_id"] == N_FEAT

    def test_isel_scalar_drops_dim(self, nc_store: Path):
        """A scalar `isel` keeps one step and drops the dimension, like `sel` with a scalar."""
        store = LabeledDataset.read_file(nc_store)
        sub = store.isel(time=0)
        assert "time" not in sub.sizes

    def test_isel_unknown_dim_raises(self, nc_store: Path):
        """`isel` refuses a name that is not a dimension."""
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="not a dimension"):
            store.isel(nope=0)

    def test_sel_slice_is_the_label_range(self, nc_store: Path):
        """`sel(time=slice(a, b))` is the CF-aware label window the old `select_time` gave."""
        store = LabeledDataset.read_file(nc_store)
        a = store.sel(time=slice("2010-06-02", "2010-06-03"))
        assert a.sizes["time"] == 2

    def test_sel_slice_rejects_a_step(self, nc_store: Path):
        """A label range takes no step -- a positional stride is `isel`'s job."""
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(ValueError, match="takes no step"):
            store.sel(time=slice("2010-06-01", "2010-06-30", 2))

    def test_deprecated_selection_aliases_still_work_and_warn(self, nc_store: Path):
        """`select*` forward to `sel*`, and `select_time` to `sel(time=slice(...))`, with a warning."""
        store = LabeledDataset.read_file(nc_store)
        with pytest.warns(DeprecationWarning, match="use sel instead"):
            a = store.select(feature_id=[101, 202])
        assert a.sizes["feature_id"] == 2
        with pytest.warns(DeprecationWarning, match="use sel_by_coord instead"):
            store.select_by_coord("feature_id", [101])
        with pytest.warns(DeprecationWarning, match=r"sel\(time=slice"):
            b = store.select_time("2010-06-02", "2010-06-03")
        assert b.sizes["time"] == 2

    def test_deprecated_name_accessors_still_work_and_warn(self, nc_store: Path):
        """The old `variables`/`coordinates`/`dimensions` names alias the `*_names` ones.

        They were renamed because a bare `variables`/`dimensions` means a mapping in xarray and
        netCDF4, while these return a `list[str]`; the aliases keep the old spelling working for
        one release and emit a `DeprecationWarning` pointing at the new name.
        """
        store = LabeledDataset.read_file(nc_store)
        for old, new in (
            ("variables", "variable_names"),
            ("coordinates", "coordinate_names"),
            ("dimensions", "dimension_names"),
        ):
            with pytest.warns(DeprecationWarning, match=f"use {new} instead"):
                aliased = getattr(store, old)
            assert aliased == getattr(store, new), old

    def test_engine_override_opens_zarr(self, zarr_store: Path):
        store = LabeledDataset.read_file(zarr_store, engine="zarr")
        assert store.variable_names == ["streamflow"]

    @pytest.mark.skipif(
        not supports_zarr_v3_strings(),
        reason=(
            "Zarr v3 string arrays need GDAL >= 3.13 (OSGeo/gdal#13782); the "
            "win-arm64 wheel bundles 3.12.4 (vcpkg has no 3.13 port). The "
            "GDAL < 3.13 degradation path is covered by "
            "test_unreadable_array_skipped_with_warning. See #1823."
        ),
    )
    def test_zarr_v3_string_coord_is_read(self, tmp_path: Path):
        """A Zarr v3 string coord is read as a normal coordinate (GDAL >= 3.13).

        Test scenario:
            GDAL's Zarr driver gained Zarr v3 string-array support in 3.13
            (https://github.com/OSGeo/gdal/issues/13782, milestone 3.13.0). The
            string coordinate (``gage_id``) now reads back as its string values
            with no warning, alongside the numeric coordinates and data. (On
            GDAL < 3.13 the array was unreadable and dropped with a warning —
            that degradation path is covered version-independently by
            ``test_unreadable_array_skipped_with_warning``.)
        """
        path = _write_zarr_v3(tmp_path / "v3.zarr")
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            store = LabeledDataset.read_file(path)
        assert "gage_id" in store.coordinate_names, "v3 string coord must be read"
        assert "feature_id" in store.coordinate_names
        assert store.variable_names == ["streamflow"]
        np.testing.assert_array_equal(
            store["gage_id"].values, np.array(["01010000", "01010500", "01011000"])
        )
        np.testing.assert_array_equal(
            store["streamflow"].values,
            np.arange(N_TIME * N_FEAT, dtype="f4").reshape(N_TIME, N_FEAT),
        )

    def test_unreadable_array_skipped_with_warning(self, tmp_path: Path, monkeypatch):
        """An array GDAL cannot read is dropped with a warning; numeric data stays.

        Test scenario:
            Exercises the degradation path (``_readable_arrays`` skips an array
            that raises on probe; ``_from_group`` warns and keeps the rest) in a
            GDAL-version-independent way: force ``gage_id`` to be reported
            unreadable, then confirm it is dropped, the ``13782`` warning fires,
            and the remaining coords + numeric data are intact. This keeps the
            ``GDAL < 3.13`` fallback covered now that 3.13 reads such arrays
            natively (see ``test_zarr_v3_string_coord_is_read``).
        """
        path = _write_zarr_v3(tmp_path / "v3.zarr")
        real_readable_arrays = (
            LabeledDataset._readable_arrays
        )  # @staticmethod -> plain fn

        def _force_skip_gage_id(grp):
            readable, skipped = real_readable_arrays(grp)
            if "gage_id" in readable:
                readable.remove("gage_id")
                skipped.append("gage_id")
            return readable, skipped

        monkeypatch.setattr(
            LabeledDataset, "_readable_arrays", staticmethod(_force_skip_gage_id)
        )
        with pytest.warns(UserWarning, match="13782"):
            store = LabeledDataset.read_file(path)
        assert "gage_id" not in store.coordinate_names, (
            "unreadable coord must be dropped"
        )
        assert "feature_id" in store.coordinate_names
        assert store.variable_names == ["streamflow"]
        np.testing.assert_array_equal(
            store["streamflow"].values,
            np.arange(N_TIME * N_FEAT, dtype="f4").reshape(N_TIME, N_FEAT),
        )

    def test_variables_subset(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store, variables=["streamflow"])
        assert store.variable_names == ["streamflow"]

    def test_variables_unknown_name_raises(self, nc_store: Path):
        """An unknown name in ``variables=`` raises KeyError and releases the handle.

        The KeyError must not leak the open GDAL handle (a leaked read handle keeps
        the file locked on Windows), so the store file is unlinkable afterward.
        """
        with pytest.raises(KeyError, match="not found"):
            LabeledDataset.read_file(nc_store, variables=["streamflow", "typo"])
        nc_store.unlink()  # raises PermissionError on Windows if the handle leaked
        assert not nc_store.exists()

    def test_getitem_and_contains(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        assert "streamflow" in store
        assert "missing" not in store
        arr = store["streamflow"]
        assert arr.dims == ("time", "feature_id")
        assert arr.shape == (N_TIME, N_FEAT)

    def test_feature_id_coord_values(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        assert list(store["feature_id"].values) == [101, 202, 303]

    def test_time_coord_decoded_to_datetime(self, nc_store: Path):
        """A CF time coordinate is decoded to datetime64, not raw numbers."""
        store = LabeledDataset.read_file(nc_store)
        times = store["time"].values
        assert np.issubdtype(times.dtype, np.datetime64), f"got {times.dtype}"
        assert str(times[0]).startswith("2010-06-01")

    def test_repr_is_structure_only(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        text = repr(store)
        assert "LabeledDataset" in text
        assert "streamflow" in text
        assert "feature_id" in text

    def test_dimensions_property(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        assert store.dimension_names == ["time", "feature_id"]

    def test_unopenable_store_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="could not open"):
            LabeledDataset.read_file(tmp_path / "does-not-exist.nc")

    def test_missing_group_raises_and_releases_handle(self, nc_store: Path):
        """A bad ``group`` name raises and does not leak the GDAL handle.

        Test scenario:
            ``read_file(group="nope")`` raises ValueError; the store file is
            then removable, proving the open handle was released before the
            raise (a leaked read handle keeps the file locked on Windows).
        """
        with pytest.raises(ValueError, match="not found"):
            LabeledDataset.read_file(nc_store, group="nope")
        nc_store.unlink()  # raises PermissionError on Windows if the handle leaked
        assert not nc_store.exists()


class TestLabeledDatasetSelect:
    """Select by label dimension and by a secondary 1-D coord."""

    def test_select_feature_id_subset(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=[101, 303])
        assert sub.sizes["feature_id"] == 2
        assert list(sub["feature_id"].values) == [101, 303]
        assert sub.sizes["time"] == N_TIME

    def test_select_reads_only_selected_data(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=[101, 303])
        np.testing.assert_array_equal(
            sub["streamflow"].values, store["streamflow"].values[:, [0, 2]]
        )

    def test_select_sparse_unsorted_reads_correct_values(self, nc_store: Path):
        """A sparse, unsorted single-dim selection reads correct values via per-run reads (ARC-49).

        `feature_id=[303, 101]` maps to positions `[2, 0]` — two non-adjacent runs in reverse order —
        exercising the contiguous-run read plus the searchsorted remap back to request order.
        """
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=[303, 101])
        np.testing.assert_array_equal(
            sub["streamflow"].values,
            store["streamflow"].values[:, [2, 0]],
            err_msg="sparse/unsorted feature select returned mis-ordered values",
        )

    def test_select_accepts_0d_array_as_scalar(self, nc_store: Path):
        """A 0-d numpy array label selects exactly like a Python scalar (N3).

        Before the fix, a 0-d ndarray was mis-classified as a sequence and
        ``select`` raised on ``list(0d_array)``; now it squeezes the dimension
        just like the equivalent Python scalar.
        """
        store = LabeledDataset.read_file(nc_store)
        by_scalar = store.sel(feature_id=101)
        by_0d = store.sel(feature_id=np.array(101))
        assert by_0d.sizes == by_scalar.sizes, "0-d array must match scalar select"
        np.testing.assert_array_equal(
            by_0d["streamflow"].values, by_scalar["streamflow"].values
        )

    def test_select_returns_new_instance(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=[202])
        assert isinstance(sub, LabeledDataset)
        assert store.sizes["feature_id"] == N_FEAT  # original untouched

    def test_select_unknown_feature_id_reported(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="999"):
            store.sel(feature_id=[101, 999])

    def test_select_unknown_dim_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="not a coordinate"):
            store.sel(bogus=[1])

    def test_select_on_coordless_name_raises_clearly(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        # 'string8' is an internal dimension with no coordinate variable.
        with pytest.raises(KeyError, match="not a coordinate"):
            store.sel(string8=[0])

    def test_select_by_coord_gage_id(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel_by_coord("gage_id", ["01010500"])
        assert sub.sizes["feature_id"] == 1
        assert list(sub["feature_id"].values) == [202]

    def test_select_by_coord_unknown_reported(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="99999999"):
            store.sel_by_coord("gage_id", ["99999999"])

    def test_select_by_coord_preserves_order(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel_by_coord("gage_id", ["01011000", "01010000"])
        assert list(sub["feature_id"].values) == [101, 303]

    def test_select_scalar_value(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=202)
        assert "feature_id" not in sub.sizes
        assert int(sub["feature_id"].values) == 202

    def test_select_by_coord_unknown_coord_name_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="not a coordinate"):
            store.sel_by_coord("nope", ["x"])

    def test_select_by_coord_requires_1d(self, tmp_path: Path):
        path = _write_streamflow(
            tmp_path / "grid.nc",
            extra_coords={"grid": (("time", "feature_id"), np.zeros((N_TIME, N_FEAT)))},
        )
        store = LabeledDataset.read_file(path)
        with pytest.raises(KeyError, match="must be 1-D"):
            store.sel_by_coord("grid", [0.0])

    def test_select_empty_list_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(ValueError, match="empty selection list"):
            store.sel(feature_id=[])

    def test_select_by_coord_empty_list_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(ValueError, match="empty selection list"):
            store.sel_by_coord("gage_id", [])

    def test_select_tuple_treated_as_list(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        from_tuple = store.sel(feature_id=(101, 202))
        from_list = store.sel(feature_id=[101, 202])
        assert from_tuple.sizes == from_list.sizes == {"time": N_TIME, "feature_id": 2}
        assert list(from_tuple["feature_id"].values) == [101, 202]

    def test_select_numpy_array_selector_keeps_request_order(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=np.array([303, 101]))
        assert list(sub["feature_id"].values) == [303, 101]


class TestLabeledDatasetTimeSlice:
    """Slice the time axis, composing with label selection."""

    def test_select_time_window(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(time=slice("2010-06-02", "2010-06-03"))
        assert sub.sizes["time"] == 2
        assert sub.sizes["feature_id"] == N_FEAT

    def test_select_time_open_ended_start(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(time=slice(None, "2010-06-02"))
        assert sub.sizes["time"] == 2

    def test_select_time_open_ended_end(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(time=slice("2010-06-03", None))
        assert sub.sizes["time"] == 2

    def test_select_time_full_range_keeps_all(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(time=slice(None, None))
        assert sub.sizes["time"] == N_TIME

    def test_select_time_composes_with_select(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel(feature_id=[101, 202]).sel(
            time=slice("2010-06-01", "2010-06-02")
        )
        assert sub.sizes == {"time": 2, "feature_id": 2}

    def test_out_of_range_window_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(ValueError, match="no entries of"):
            store.sel(time=slice("2020-01-01", "2020-12-31"))

    def test_unknown_time_dim_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="not a coordinate"):
            store.sel(when=slice("2010-06-01", None))

    def test_cftime_axis(self, tmp_path: Path):
        """A non-standard calendar decodes to cftime objects and still slices by label.

        Args:
            tmp_path: Destination for the store.

        Test scenario:
            Written with GDAL and `cftime.date2num` (#1798). `cftime` is a hard dependency --
            `pyramids.netcdf.utils` imports it unguarded -- so encoding a NoLeap axis needs no
            optional engine; only the CF `units` / `calendar` attribute pair, which GDAL writes
            as readily as xarray does.
        """
        times = [cftime.DatetimeNoLeap(2010, 6, d) for d in (1, 2, 3, 4)]
        units = "days since 2010-06-01"
        path = tmp_path / "cftime.nc"
        dataset = gdal.GetDriverByName("netCDF").CreateMultiDimensional(str(path))
        root = dataset.GetRootGroup()
        time_dim = root.CreateDimension("time", None, None, 4)
        feature_dim = root.CreateDimension("feature_id", None, None, 2)
        text = gdal.ExtendedDataType.CreateString()
        time_array = root.CreateMDArray(
            "time", [time_dim], gdal.ExtendedDataType.Create(gdal.GDT_Float64)
        )
        time_array.Write(
            np.asarray(cftime.date2num(times, units, calendar="noleap"), dtype="f8")
        )
        for key, value in (("units", units), ("calendar", "noleap")):
            attribute = time_array.CreateAttribute(key, [], text)
            attribute.Write(value)
            del attribute
        root.CreateMDArray(
            "feature_id", [feature_dim], gdal.ExtendedDataType.Create(gdal.GDT_Int32)
        ).Write(np.array([1, 2], dtype="int32"))
        root.CreateMDArray(
            "q", [time_dim, feature_dim], gdal.ExtendedDataType.Create(gdal.GDT_Float32)
        ).Write(np.zeros((4, 2), "f4"))
        del time_array, feature_dim, time_dim, root
        dataset.Close()

        store = LabeledDataset.read_file(path)
        sub = store.sel(time=slice("2010-06-02", "2010-06-03"))
        assert sub.sizes["time"] == 2
        # a non-standard calendar decodes to cftime objects, not datetime64.
        decoded = store["time"].values
        assert isinstance(decoded[0], cftime.DatetimeNoLeap), f"got {type(decoded[0])}"


class TestLabeledDatasetClose:
    """close() / context manager release the GDAL store handle."""

    def test_close_releases_handle(self, nc_store: Path):
        """After close() the file is unlocked and can be removed (Windows)."""
        store = LabeledDataset.read_file(nc_store)
        assert store["streamflow"].shape == (N_TIME, N_FEAT)
        store.close()
        nc_store.unlink()
        assert not nc_store.exists(), "file must be removable after close()"

    def test_context_manager_closes(self, nc_store: Path):
        """The store is usable inside a with-block and closed on exit."""
        with LabeledDataset.read_file(nc_store) as store:
            assert store.variable_names == ["streamflow"]
        nc_store.unlink()
        assert not nc_store.exists(), "file must be removable after the with-block"


class TestLabeledDatasetBbox:
    """Bbox subset via the in-file 1-D lat/lon coords."""

    def test_bbox_keeps_inside_features(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel_bbox((-76.5, 40.5, -74.5, 41.5))
        assert list(sub["feature_id"].values) == [202]

    def test_bbox_inclusive_bounds(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel_bbox((-77.0, 40.0, -75.0, 42.0))
        assert list(sub["feature_id"].values) == [101, 202, 303]

    def test_bbox_composes_with_time(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        sub = store.sel_bbox((-76.5, 40.5, -74.5, 41.5)).sel(
            time=slice("2010-06-01", "2010-06-02")
        )
        assert sub.sizes == {"time": 2, "feature_id": 1}

    def test_empty_bbox_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(ValueError, match="no labels inside bbox"):
            store.sel_bbox((0.0, 0.0, 1.0, 1.0))

    def test_unknown_coord_raises(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(KeyError, match="not a coordinate"):
            store.sel_bbox((-77, 40, -75, 42), lon="x")

    def test_non_1d_coord_raises(self, tmp_path: Path):
        path = _write_streamflow(
            tmp_path / "grid.nc",
            extra_coords={"grid": (("time", "feature_id"), np.zeros((N_TIME, N_FEAT)))},
        )
        store = LabeledDataset.read_file(path)
        with pytest.raises(KeyError, match="must be 1-D"):
            store.sel_bbox((-77, 40, -75, 42), lon="grid")

    def test_mismatched_dims_raises(self, tmp_path: Path):
        path = _write_streamflow(
            tmp_path / "mismatch.nc",
            extra_coords={"t_lon": (("time",), np.zeros(N_TIME))},
        )
        store = LabeledDataset.read_file(path)
        with pytest.raises(KeyError, match="same dimension"):
            store.sel_bbox((-77, 40, -75, 42), lon="t_lon")

    def test_bbox_custom_lon_lat_names(self, tmp_path: Path):
        path = _write_streamflow(tmp_path / "xy.nc", lat_name="y", lon_name="x")
        store = LabeledDataset.read_file(path)
        sub = store.sel_bbox((-76.5, 40.5, -74.5, 41.5), lon="x", lat="y")
        assert list(sub["feature_id"].values) == [202]


class TestLabeledDatasetWrite:
    """Typed tabular write-out (DataFrame / Parquet / CSV)."""

    def test_to_dataframe_is_tidy(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        df = store.to_dataframe()
        assert len(df) == N_TIME * N_FEAT
        for col in ("time", "feature_id", "streamflow"):
            assert col in df.columns

    def test_the_fixture_reproduces_what_xarray_wrote(self, nc_store: Path):
        """Pin the two details `_write_streamflow`'s fidelity claim rests on.

        Test scenario:
            That docstring says the GDAL-written file reads indistinguishably from the
            xarray-written one it replaced, and names what carries it: `gage_id` declared
            right after `time` (the reader surfaces coordinates in declaration order) and
            `feature_id` written `Int32` (xarray's netCDF writer narrows an `int64`
            coordinate that fits). Nothing else asserts either -- `test_to_dataframe_is_tidy`
            checks column membership, not order -- so without this a change to the
            declaration order or the Int32 choice would silently alter what every other test
            in this file reads.
        """
        frame = LabeledDataset.read_file(nc_store).to_dataframe()
        assert list(frame.columns) == [
            "time",
            "gage_id",
            "feature_id",
            "latitude",
            "longitude",
            "streamflow",
        ], list(frame.columns)
        assert frame["feature_id"].dtype == np.dtype("int32"), frame["feature_id"].dtype

    def test_to_dataframe_time_is_datetime(self, nc_store: Path):
        """The tidy table's time column is decoded datetimes, not raw numbers."""
        store = LabeledDataset.read_file(nc_store)
        df = store.to_dataframe()
        assert np.issubdtype(df["time"].dtype, np.datetime64), f"got {df['time'].dtype}"

    def test_to_dataframe_values_match(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        df = store.sel(feature_id=[101]).to_dataframe()
        assert len(df) == N_TIME
        assert set(df["feature_id"]) == {101}
        # streamflow for feature_id 101 (column 0) across the 4 timesteps.
        assert list(df["streamflow"]) == [0.0, 3.0, 6.0, 9.0]

    def test_to_parquet_round_trip(self, tmp_path: Path, nc_store: Path):
        pytest.importorskip("pyarrow")
        store = LabeledDataset.read_file(nc_store)
        out = store.to_parquet(tmp_path / "q.parquet")
        assert out.exists()
        back = pd.read_parquet(out)
        assert len(back) == N_TIME * N_FEAT
        assert set(back["feature_id"]) == {101, 202, 303}

    def test_to_csv_round_trip(self, tmp_path: Path, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        out = store.to_csv(tmp_path / "q.csv")
        assert out.exists()
        back = pd.read_csv(out)
        assert len(back) == N_TIME * N_FEAT

    def test_small_store_does_not_warn(self, nc_store: Path):
        store = LabeledDataset.read_file(nc_store)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            store.to_dataframe()

    def test_large_store_warns_before_realising(self, nc_store: Path, monkeypatch):
        monkeypatch.setattr("pyramids.netcdf.labeled._LARGE_REALISE_BYTES", 0)
        store = LabeledDataset.read_file(nc_store)
        with pytest.warns(UserWarning, match="realising"):
            store.to_dataframe()

    def test_to_parquet_missing_pyarrow_raises(
        self, tmp_path: Path, nc_store, monkeypatch
    ):
        def _raise(_msg):
            raise OptionalPackageDoesNotExist("no pyarrow")

        monkeypatch.setattr("pyramids.netcdf.labeled.import_pyarrow", _raise)
        store = LabeledDataset.read_file(nc_store)
        with pytest.raises(OptionalPackageDoesNotExist):
            store.to_parquet(tmp_path / "q.parquet")


class TestLabeledDatasetRemoteOpen:
    """Remote open wiring: URL -> /vsi translation + anon config (no network)."""

    def test_remote_zarr_translated_and_anon(self, monkeypatch):
        captured = {}

        def fake_openex(path, flags):
            captured["path"] = path
            # Scoped to the store's bucket now rather than thread-local, so
            # the VSICurl workers reading the chunks see it too (#983); the
            # global getter never sees a path-specific option.
            captured["no_sign"] = gdal.GetPathSpecificOption(
                _strip_container_prefix(path), "AWS_NO_SIGN_REQUEST", None
            ) or gdal.GetConfigOption("AWS_NO_SIGN_REQUEST")
            return None

        monkeypatch.setattr(labeled_mod.gdal, "OpenEx", fake_openex)
        with pytest.raises(ValueError, match="could not open"):
            LabeledDataset.read_file("s3://bucket/chrtout.zarr", anon=True)
        assert captured["path"] == 'ZARR:"/vsis3/bucket/chrtout.zarr"'
        assert captured["no_sign"] == "YES"

    def test_remote_netcdf_translated_without_anon(self, monkeypatch):
        captured = {}

        def fake_openex(path, flags):
            captured["path"] = path
            captured["no_sign"] = gdal.GetConfigOption("AWS_NO_SIGN_REQUEST")
            return None

        monkeypatch.setattr(labeled_mod.gdal, "OpenEx", fake_openex)
        with pytest.raises(ValueError, match="could not open"):
            LabeledDataset.read_file("s3://bucket/channel_rt.nc")
        assert captured["path"] == "/vsis3/bucket/channel_rt.nc"
        assert captured["no_sign"] in (None, "", "NO")


class TestIsRemoteUrl:
    """Unit tests for the ``_is_remote_url`` scheme classifier."""

    @pytest.mark.parametrize(
        "scheme", ["s3", "gs", "gcs", "az", "abfs", "http", "https", "S3", "HTTPS"]
    )
    def test_remote_schemes_are_remote(self, scheme: str):
        """Every supported object-store / web scheme is classified remote."""
        assert _is_remote_url(f"{scheme}://host/store") is True

    @pytest.mark.parametrize("scheme", ["ftp", "sftp", "mailto"])
    def test_unknown_schemes_are_not_remote(self, scheme: str):
        """A scheme outside the known set is not classified remote."""
        assert _is_remote_url(f"{scheme}://host/store") is False

    def test_file_uris_are_claimed_because_they_need_rewriting(self):
        """`file://` is known and local, but GDAL cannot open the URI form.

        It sat in the unknown-scheme group above, which conflated "is it remote?"
        with "does it need rewriting?" — the second is what this predicate
        answers, and `file://` must be stripped to a plain path before GDAL sees
        it (#918).
        """
        assert _is_remote_url("file:///data/store.zarr") is True

    @pytest.mark.parametrize(
        "source",
        ["/data/x.nc", "relative/path/x.zarr", r"C:\data\x.nc", "x.zarr", ""],
    )
    def test_local_paths_are_not_remote(self, source: str):
        """Local filesystem paths are not classified remote."""
        assert _is_remote_url(source) is False


class TestIsZarrStore:
    """Unit tests for the ``_is_zarr_store`` kind classifier."""

    @pytest.mark.parametrize(
        "engine, expected", [("zarr", True), ("netcdf4", False), ("h5netcdf", False)]
    )
    def test_explicit_engine_wins(self, engine: str, expected: bool):
        """An explicit ``engine`` overrides any suffix heuristic."""
        path = "store.nc" if expected else "store.zarr"
        assert _is_zarr_store(path, engine) is expected

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("store.zarr", True),
            ("store.zarr/", True),
            ("store.zarr\\", True),
            ("s3://bucket/store.zarr", True),
            ("store.nc", False),
            ("store", False),
        ],
    )
    def test_suffix_heuristic_when_no_engine(self, path: str, expected: bool):
        """With ``engine=None`` the ``.zarr`` suffix (trailing slash trimmed) decides."""
        assert _is_zarr_store(path, None) is expected
