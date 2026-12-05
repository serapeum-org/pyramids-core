r"""Guard: the ``src/`` call paths #1698 migrated stay off the deprecated flat API.

#1643 migrated this repo's tests, notebooks and docs to the engine-accessor form, and its
acceptance was "no ``DeprecationWarning`` from first-party code" -- but its scope stopped at
``src/``, so the library and the CLI kept calling the flat facades deprecated in #1639. The cost
of that lands downstream rather than here: those warnings fire inside *consumers'* suites,
attributed to ``site-packages/pyramids/...``, where no downstream caller can fix or silence them.

Each case drives one migrated call path and asserts it emits no ``DeprecationWarning`` whose
attributed file lives inside the ``pyramids`` package. The attribution is what makes the assertion
specific rather than blanket: the facades warn with ``stacklevel=2``, so a leak from first-party
code carries a ``pyramids/...`` filename, while a test calling the flat API itself carries this
file's name and is ignored.

Scaled to the diff: one parametrized body rather than a test class per call site, since the paths
differ only in how they are driven. Two of the branch's migrated lines are deliberately not
cases here: ``dataset/_wms.py``'s two ``output=`` writes need a live WMS service, and three of
the four sibling ``fetch`` commands are covered by ``tests/cli/test_cli_ogc.py`` instead, whose
stand-in dataset carries an ``io`` engine -- only ``fetch wcs`` is driven here.

**What this does and does not prove.** It is an enumeration of the paths #1698 migrated, not a
sweep of ``src/``, so it cannot fail on a *new* offender somewhere else. That is a deliberate
limit, not an oversight: a static sweep cannot work here, because the same method name is
canonical on one class and deprecated on another -- ``_IO.read_array`` is the engine's own
method while ``Dataset.read_array`` is the deprecated facade -- so resolving the receiver's
class is required, and AST-only prototypes returned 124 and 651 candidates, nearly all of them
correct code.

A suite-wide sweep *is* possible, and now exists: ``pyproject.toml`` declares
``filterwarnings = ['error::DeprecationWarning:pyramids\..*']``, which fails any test whose
``DeprecationWarning`` is attributed to a module inside the package (#1747). An earlier version of
this docstring claimed an ini entry could not express a package prefix because pytest anchors the
module field with ``\Z`` -- that is true of the command-line ``-W`` form only; pytest's own parser
passes ``escape=False`` for ini entries and marks, and matches the field with ``re.match``, so a
prefix works. These nine cases are kept anyway: they pin the specific paths #1698 migrated and
name them, which a blanket rule does not.

The Zarr cases patch the canonical engine method instead of writing a real store, so the module
runs without ``dask`` or the ``pyramids-lazy`` backend.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

import pyramids
from pyramids.base.georeference import GeoReference
from pyramids.cli import main
from pyramids.dataset import Dataset
from pyramids.dataset.collection import DatasetCollection
from pyramids.dataset.engines.analysis import _Analysis
from pyramids.dataset.engines.io import _IO
from pyramids.dataset.ops.reproject import _align_sync
from pyramids.netcdf import NetCDFBase

pytestmark = pytest.mark.core

_PACKAGE_DIR = Path(pyramids.__file__).parent.resolve()
_NO_EPSG_CRS = "+proj=ortho +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
_NC = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "netcdf"
    / "cf__6v__1d2-2d4__geog__y-asc.nc"
)


def _first_party_leaks(records: list[warnings.WarningMessage]) -> list[str]:
    """The recorded deprecations whose attributed file sits inside the ``pyramids`` package.

    Args:
        records: What ``warnings.catch_warnings(record=True)`` collected.

    Returns:
        list[str]: One sorted ``file:line message`` entry per in-package leak.
    """
    return sorted(
        f"{Path(record.filename).name}:{record.lineno} {record.message}"
        for record in records
        if issubclass(record.category, DeprecationWarning)
        and _PACKAGE_DIR in Path(record.filename).resolve().parents
    )


def _raster(tmp_path: Path, name: str = "src.tif") -> str:
    """Write a 3x3 EPSG:4326 float raster and return its path.

    Args:
        tmp_path: pytest temp dir.
        name: File name to write under ``tmp_path``.

    Returns:
        str: Path to the written raster.
    """
    path = str(tmp_path / name)
    Dataset.from_array(
        np.arange(9.0, dtype="float32").reshape(3, 3),
        geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
    ).io.to_file(path)
    return path


def _write_stack(tmp_path: Path, *, dated: bool = False) -> list[str]:
    """Write three co-registered 3x3 rasters and return their paths.

    Args:
        tmp_path: pytest temp dir.
        dated: Name the files ``YYYY.MM.DD.tif`` so the stack can carry a time axis.

    Returns:
        list[str]: The three written raster paths, in time order.
    """
    names = ("2022.01.01", "2022.01.02", "2022.01.03") if dated else ("t0", "t1", "t2")
    paths = []
    for index, name in enumerate(names):
        path = str(tmp_path / f"{name}.tif")
        Dataset.from_array(
            np.full((3, 3), float(index), dtype="float32"),
            geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
        ).io.to_file(path)
        paths.append(path)
    return paths


def _stack_glob(tmp_path: Path, *, dated: bool = False) -> str:
    """Write the three-raster stack and return a glob matching it, for the CLI's ``glob`` arg.

    Args:
        tmp_path: pytest temp dir.
        dated: See :func:`_write_stack`.

    Returns:
        str: A glob matching the three rasters.
    """
    _write_stack(tmp_path, dated=dated)
    return str(tmp_path / ("2022.01.0*.tif" if dated else "t*.tif"))


def _no_epsg_reference() -> Dataset:
    """A raster whose CRS carries no EPSG code, forcing the direct per-timestep arm.

    ``align`` / ``to_crs`` route an EPSG-coded target through the plan-once ``Aligner`` /
    ``Reprojector``; only an EPSG-less target falls back to the ``_named_op`` fan-out that
    this guard covers.

    Returns:
        Dataset: A 2x3 raster on a bespoke orthographic PROJ4 CRS.
    """
    base = Dataset.from_array(
        np.zeros((2, 3), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=2.0, epsg=4326),
    )
    reference = base.spatial.to_crs(_NO_EPSG_CRS)
    assert reference.epsg is None, (
        f"the reference must be EPSG-less to reach the direct arm, got {reference.epsg}"
    )
    return reference


def _drive_collection_reduce(tmp_path: Path, monkeypatch: Any) -> None:
    """``collection reduce`` writes its reduction (cli_collection.py, the from_array result).

    The reduction itself runs through the lazy backend, which is not a core dependency, so it
    is stubbed to a plain array: the line under test is the *write* that follows it.
    """
    monkeypatch.setattr(
        DatasetCollection,
        "mean",
        lambda self, **kwargs: np.zeros((1, 3, 3), dtype="float32"),
    )
    stack = _stack_glob(tmp_path)
    out = str(tmp_path / "reduced.tif")
    assert main(["collection", "reduce", stack, out, "--reduce", "mean"]) == 0, (
        "must exit 0"
    )


def _drive_collection_resample(tmp_path: Path, monkeypatch: Any) -> None:
    """``collection resample`` writes one raster per window (cli_collection.py, per-window).

    ``resample`` is stubbed for the same reason as the reducer above — the per-window write is
    the line under test, not the windowing.
    """
    window = Dataset.read_file(_raster(tmp_path, "window.tif"))
    monkeypatch.setattr(
        DatasetCollection, "resample", lambda self, *a, **k: [("2022-01-01", window)]
    )
    stack = _stack_glob(tmp_path, dated=True)
    out = str(tmp_path / "windows")
    argv = [
        "collection",
        "resample",
        stack,
        out,
        "--freq",
        "1D",
        "--date-format",
        "%Y.%m.%d",
    ]
    assert main(argv) == 0, "must exit 0"


def _drive_collection_crop(tmp_path: Path, monkeypatch: Any) -> None:
    """``DatasetCollection.crop`` fans out per timestep through ``_named_op``."""
    collection = DatasetCollection.from_files(_write_stack(tmp_path))
    collection.crop(bbox=(0.0, 0.0, 2.0, 2.0), epsg=4326)


def _drive_collection_align(tmp_path: Path, monkeypatch: Any) -> None:
    """``DatasetCollection.align`` fans out directly for an EPSG-less reference."""
    collection = DatasetCollection.from_files(_write_stack(tmp_path))
    collection.align(_no_epsg_reference(), method="nearest")


def _drive_collection_to_crs(tmp_path: Path, monkeypatch: Any) -> None:
    """``DatasetCollection.to_crs`` fans out directly for an EPSG-less target CRS."""
    DatasetCollection.from_files(_write_stack(tmp_path)).to_crs(_NO_EPSG_CRS)


def _drive_deferred_align_body(tmp_path: Path, monkeypatch: Any) -> None:
    """``_align_sync`` is the deferred twin of ``Aligner``'s already-migrated eager arm."""
    reference = Dataset.from_array(
        np.zeros((2, 3), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=2.0, epsg=4326),
    )
    source = Dataset.read_file(_raster(tmp_path, "align_src.tif"))
    _align_sync(reference, "nearest", source)


def _drive_raster_export_zarr(tmp_path: Path, monkeypatch: Any) -> None:
    """``raster export zarr`` reaches the io engine (store write stubbed out)."""
    monkeypatch.setattr(_IO, "to_zarr", lambda self, *a, **k: None, raising=True)
    out = str(tmp_path / "store.zarr")
    assert main(["raster", "export", "zarr", _raster(tmp_path), out]) == 0, (
        "must exit 0"
    )


def _drive_raster_import_zarr(tmp_path: Path, monkeypatch: Any) -> None:
    """``raster import zarr`` writes the dataset it read back out (store read stubbed out)."""
    source = Dataset.read_file(_raster(tmp_path))
    monkeypatch.setattr(
        Dataset, "from_zarr", classmethod(lambda cls, *a, **k: source), raising=True
    )
    store = tmp_path / "store.zarr"
    store.mkdir()
    out = str(tmp_path / "from_zarr.tif")
    assert main(["raster", "import", "zarr", str(store), out]) == 0, "must exit 0"


def _drive_nc_export_zarr(tmp_path: Path, monkeypatch: Any) -> None:
    """``nc export zarr`` reaches the io engine on a variable (store write stubbed out)."""
    monkeypatch.setattr(_IO, "to_zarr", lambda self, *a, **k: None, raising=True)
    out = str(tmp_path / "nc_store.zarr")
    argv = ["nc", "export", "zarr", str(_NC), out, "--var", "Band1"]
    assert main(argv) == 0, "must exit 0"


def _drive_fetch_wcs(tmp_path: Path, monkeypatch: Any) -> None:
    """`fetch wcs` writes the fetched raster through the io engine (cli_ogc.py).

    One of four sibling commands -- `fetch wms` / `wcs` / `wmts` / `ogc-coverages` -- whose
    write lines are identical; the other three are exercised by `tests/cli/test_cli_ogc.py`,
    whose stand-in dataset now carries an `io` engine. The reader is stubbed so no request
    leaves the machine.
    """
    source = Dataset.read_file(_raster(tmp_path, "wcs_src.tif"))
    monkeypatch.setattr(
        Dataset, "from_wcs", classmethod(lambda cls, *a, **k: source), raising=True
    )
    out = str(tmp_path / "wcs.tif")
    argv = ["fetch", "wcs", "https://example.invalid/wcs", out, "--coverage", "dem"]
    argv += ["--bbox", "0", "0", "1", "1"]
    assert main(argv) == 0, "must exit 0"


def _drive_raster_export_image(tmp_path: Path, monkeypatch: Any) -> None:
    """`raster export image` renders through the analysis engine (cli_dataset_export.py).

    Rendering calls `require_cleopatra()`, so the engine method is stubbed with a minimal
    image double -- the same reason the Zarr cases stub theirs. That keeps the whole module
    extras-free and `core`-markable. Marking this one case `plot` instead would leave it
    carrying both markers, so the bare-wheel job would select it on `core` and then silently
    dependency-skip it.
    """

    class _Image:
        """The only thing `_cmd_to_image` asks of the render result: a `save`."""

        def save(self, path: str) -> None:
            with open(path, "wb"):
                pass

    monkeypatch.setattr(
        _Analysis, "to_image", lambda self, *a, **k: _Image(), raising=True
    )
    out = str(tmp_path / "out.png")
    assert main(["raster", "export", "image", _raster(tmp_path), out]) == 0, (
        "must exit 0"
    )


def _drive_raster_zonal_stats_classes(tmp_path: Path, monkeypatch: Any) -> None:
    """`raster zonal-stats --classes` aggregates through the analysis engine.

    The `--classes` arm was the flat straggler in `_resolve_zonal_table`; the vector-`zones`
    arm one line below was already on the engine. Nothing in the suite passed `--classes`, so
    this is also the only coverage the migrated line has.
    """
    values = _raster(tmp_path, "values.tif")
    classes = str(tmp_path / "classes.tif")
    Dataset.from_array(
        np.repeat([[1, 1, 2]], 3, axis=0).astype("float32"),
        geo_ref=GeoReference(top_left_corner=(0, 3), cell_size=1.0, epsg=4326),
    ).io.to_file(classes)
    argv = ["raster", "zonal-stats", values, "--classes", classes, "--stats", "mean"]
    assert main(argv) == 0, "must exit 0"


def _drive_raster_get_metadata(tmp_path: Path, monkeypatch: Any) -> None:
    """`raster get-metadata` reads through the one-word name (cli_dataset_inspect.py)."""
    argv = ["raster", "get-metadata", _raster(tmp_path), "--json"]
    assert main(argv) == 0, "must exit 0"


def _drive_analysis_footprint(tmp_path: Path, monkeypatch: Any) -> None:
    """`analysis.footprint` vectorises through the vector engine (engines/analysis.py).

    The canonical accessor leaked a deprecation of its own, which is the harm #1698 names in
    its sharpest form: a caller already on the engine API could not act on it.
    """
    Dataset.read_file(_raster(tmp_path)).analysis.footprint()


def _drive_netcdf_to_dict(tmp_path: Path, monkeypatch: Any) -> None:
    """`NetCDFBase.to_dict` reads global attributes through the one-word name (netcdf/dict_io.py)."""
    NetCDFBase.read_file(str(_NC)).to_dict()


def _drive_netcdf_info(tmp_path: Path, monkeypatch: Any) -> None:
    """`NetCDFBase.info` prints global attributes through the one-word name (netcdf/netcdf.py)."""
    NetCDFBase.read_file(str(_NC)).info(buf=io.StringIO())


def _drive_netcdf_summary(tmp_path: Path, monkeypatch: Any) -> None:
    """`NetCDFBase.summary` iterates variables through the one-word name (netcdf/netcdf.py)."""
    NetCDFBase.read_file(str(_NC)).summary()


_CASES: list[tuple[str, Callable[[Path, Any], None]]] = [
    ("collection reduce", _drive_collection_reduce),
    ("collection resample", _drive_collection_resample),
    ("DatasetCollection.crop", _drive_collection_crop),
    ("DatasetCollection.align", _drive_collection_align),
    ("DatasetCollection.to_crs", _drive_collection_to_crs),
    ("_align_sync", _drive_deferred_align_body),
    ("raster export zarr", _drive_raster_export_zarr),
    ("raster import zarr", _drive_raster_import_zarr),
    ("nc export zarr", _drive_nc_export_zarr),
    ("fetch wcs", _drive_fetch_wcs),
    ("raster export image", _drive_raster_export_image),
    ("raster zonal-stats --classes", _drive_raster_zonal_stats_classes),
    ("raster get-metadata", _drive_raster_get_metadata),
    ("analysis.footprint", _drive_analysis_footprint),
    ("NetCDFBase.to_dict", _drive_netcdf_to_dict),
    ("NetCDFBase.info", _drive_netcdf_info),
    ("NetCDFBase.summary", _drive_netcdf_summary),
]


class TestMigratedPathsDoNotUseTheFlatApi:
    """Every ``src/``-side call path that #1698 migrated off the deprecated flat facades."""

    @pytest.mark.parametrize(
        ("label", "drive"), _CASES, ids=[label for label, _ in _CASES]
    )
    def test_path_emits_no_first_party_deprecation(
        self, label: str, drive: Callable[[Path, Any], None], tmp_path, monkeypatch
    ):
        """Driving the path must not warn from inside the package.

        Args:
            label: The call path under test, named in the failure message.
            drive: Callable that exercises that one path.
            tmp_path: pytest temp dir.
            monkeypatch: Used by the Zarr cases to stub the canonical engine method.

        Test scenario:
            Each path used to call a deprecated flat facade (``ds.to_file``, ``ds.to_zarr``,
            ``ds.align``, or a ``_named_op`` dispatch onto the flat name), so it emitted a
            ``DeprecationWarning`` attributed to its own ``src/pyramids`` file. After the
            migration the attributed-leak list must be empty.
        """
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            drive(tmp_path, monkeypatch)
        leaks = _first_party_leaks(records)
        assert leaks == [], f"{label} leaked a first-party deprecation: {leaks}"
