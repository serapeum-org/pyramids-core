"""ARC-27: FeatureCollection.schema property + list_layers classmethod.

``schema`` reports the fiona-style (geometry type + field types) dict.
``list_layers`` introspects a multi-layer file without loading its
contents.
"""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from pyramids.feature import FeatureCollection, _read

pytestmark = pytest.mark.core


@pytest.fixture
def points_fc() -> FeatureCollection:
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"id": [1, 2], "score": [0.5, 1.5]},
            geometry=[Point(0, 0), Point(1, 1)],
            crs="EPSG:4326",
        )
    )


@pytest.fixture
def mixed_geom_fc() -> FeatureCollection:
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"kind": ["pt", "ln", "poly"]},
            geometry=[
                Point(0, 0),
                LineString([(0, 0), (1, 1)]),
                Polygon([(0, 0), (1, 0), (1, 1)]),
            ],
            crs="EPSG:4326",
        )
    )


@pytest.fixture
def two_layer_gpkg(tmp_path: Path) -> Path:
    rivers = gpd.GeoDataFrame(
        {"name": ["r1", "r2"]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs="EPSG:4326",
    )
    lakes = gpd.GeoDataFrame(
        {"name": ["l1"]}, geometry=[box(10, 10, 11, 11)], crs="EPSG:4326"
    )
    p = tmp_path / "multi.gpkg"
    rivers.to_file(p, driver="GPKG", layer="rivers")
    lakes.to_file(p, driver="GPKG", layer="lakes")
    return p


class TestSchema:
    """``fc.schema`` returns fiona-style {"geometry": ..., "properties": ...}."""

    def test_points_schema(self, points_fc: FeatureCollection):
        s = points_fc.schema
        assert s["geometry"] == "Point"
        assert set(s["properties"]) == {"id", "score"}
        assert "geometry" not in s["properties"]
        # Values are dtype strings, not dtype objects.
        assert all(isinstance(v, str) for v in s["properties"].values())

    def test_mixed_geom_schema(self, mixed_geom_fc: FeatureCollection):
        """Mixed geometry types report 'Unknown' (fiona convention)."""
        assert mixed_geom_fc.schema["geometry"] == "Unknown"

    def test_empty_schema(self):
        """Empty FC reports 'Unknown' geom but still exposes properties."""
        empty = FeatureCollection(gpd.GeoDataFrame({"x": []}, geometry=[]))
        s = empty.schema
        assert s["geometry"] == "Unknown"
        # The dtype inferred by pandas for an empty float column is
        # 'float64'; we just assert the column is there (don't pin
        # the exact dtype string, which varies across pandas versions).
        assert "x" in s["properties"]

    def test_schema_subclass_preserved(self, points_fc: FeatureCollection):
        """The returned dict is a plain dict (easy to json.dump)."""
        assert type(points_fc.schema) is dict


class TestListLayers:
    """``FeatureCollection.list_layers(path)`` enumerates layers."""

    def test_multi_layer_gpkg(self, two_layer_gpkg: Path):
        layers = FeatureCollection.list_layers(two_layer_gpkg)
        assert isinstance(layers, list)
        assert all(isinstance(n, str) for n in layers)
        assert set(layers) == {"rivers", "lakes"}

    def test_single_layer_geojson(self, tmp_path: Path):
        """A GeoJSON is single-layer; list_layers returns one name."""
        gdf = gpd.GeoDataFrame({"v": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326")
        p = tmp_path / "solo.geojson"
        gdf.to_file(p, driver="GeoJSON")
        layers = FeatureCollection.list_layers(p)
        assert len(layers) == 1

    def test_list_layers_is_cheap(self, two_layer_gpkg: Path, monkeypatch):
        """``list_layers`` must NOT load the whole dataset.

        Introspection only — intercept ``gpd.read_file`` and assert it
        is never called by ``list_layers``. This defends against
        someone replacing the implementation with
        ``gpd.read_file(p).name`` in a hurry.
        """
        import geopandas

        called: list = []

        def _fail_read_file(*a, **kw):
            called.append((a, kw))
            raise AssertionError("read_file must not be called")

        monkeypatch.setattr(geopandas, "read_file", _fail_read_file)
        layers = FeatureCollection.list_layers(two_layer_gpkg)
        assert set(layers) == {"rivers", "lakes"}
        assert not called, "list_layers triggered a full read"


class TestMetadataReadersResolvePathsAlike:
    """`list_layers`, `feature_count` and `feature_info` hand pyogrio the same path."""

    @pytest.fixture
    def opened(self, monkeypatch) -> list[str]:
        """The paths handed to pyogrio, which is replaced so that no file or network is read."""
        paths: list[str] = []

        def layers(path):
            paths.append(path)
            return [["only", "Point"]]

        def info(path, **_options):
            paths.append(path)
            return {"features": 1}

        monkeypatch.setattr(_read.pyogrio, "list_layers", layers)
        monkeypatch.setattr(_read.pyogrio, "read_info", info)
        FeatureCollection.list_layers_cache_clear()
        yield paths
        FeatureCollection.list_layers_cache_clear()

    @pytest.fixture
    def folder(self, tmp_path: Path, monkeypatch) -> Path:
        """A working directory holding `a.geojson` and `z.zip` with one member."""
        (tmp_path / "a.geojson").write_text("{}")
        with zipfile.ZipFile(tmp_path / "z.zip", "w") as archive:
            archive.writestr("inner.geojson", "{}")
        monkeypatch.chdir(tmp_path)
        return tmp_path

    @pytest.mark.parametrize(
        ("path", "resolved"),
        [
            pytest.param("a.geojson", "a.geojson", id="local"),
            pytest.param(Path("a.geojson"), "a.geojson", id="local-path-object"),
            pytest.param("z.zip", "/vsizip/z.zip/inner.geojson", id="archive"),
            pytest.param(
                "/vsizip/z.zip/inner.geojson", "/vsizip/z.zip/inner.geojson", id="vsi"
            ),
            pytest.param("s3://b/a.gpkg", "/vsis3/b/a.gpkg", id="s3"),
            pytest.param("https://h/a.gpkg", "/vsicurl/https://h/a.gpkg", id="https"),
        ],
    )
    def test_every_kind_of_path(self, folder, opened, path, resolved):
        """Local, archived and remote paths are rewritten the same way by all three."""
        FeatureCollection.list_layers(path)
        FeatureCollection.feature_count(path)
        FeatureCollection.feature_info(path)
        assert [p.replace("\\", "/") for p in opened] == [resolved] * 3

    @pytest.mark.parametrize("reader", ["list_layers", "feature_count", "feature_info"])
    def test_a_missing_file_is_reported_by_name(self, folder, opened, reader):
        """The error names the method that was called and quotes the path."""
        with pytest.raises(FileNotFoundError) as caught:
            getattr(FeatureCollection, reader)("it's.gpkg")
        assert str(caught.value) == f'{reader}: no file at "it\'s.gpkg".'
        assert opened == []


class TestFilesInsideAnArchive:
    """The metadata readers accept every path into an archive that `read_file` accepts."""

    @pytest.fixture
    def folder(self, tmp_path: Path, monkeypatch) -> Path:
        """A working directory with one two-feature file, bare and in four kinds of archive."""
        monkeypatch.chdir(tmp_path)
        points = gpd.GeoDataFrame(
            {"v": [1, 2]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326"
        )
        points.to_file("roads.geojson", driver="GeoJSON")
        with zipfile.ZipFile("data.zip", "w") as archive:
            archive.write("roads.geojson")
            archive.write("roads.geojson", "sub/roads.geojson")
        for name, mode in (("d.tar", "w"), ("d.tar.gz", "w:gz"), ("d.tgz", "w:gz")):
            with tarfile.open(name, mode) as archive:
                archive.add("roads.geojson")
        FeatureCollection.list_layers_cache_clear()
        return tmp_path

    @pytest.mark.parametrize(
        "path",
        [
            "data.zip/roads.geojson",
            "data.zip/sub/roads.geojson",
            "d.tar/roads.geojson",
            "d.tar.gz/roads.geojson",
            "d.tgz/roads.geojson",
        ],
    )
    @pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
    def test_a_member_is_found(self, folder, path, absolute):
        """All three describe the file that `read_file` reads."""
        source = f"{folder.as_posix()}/{path}" if absolute else path
        assert len(FeatureCollection.read_file(source)) == 2
        assert FeatureCollection.feature_count(source) == 2
        assert FeatureCollection.feature_info(source).feature_count == 2
        assert FeatureCollection.list_layers(source) == ["roads"]

    @pytest.mark.parametrize("reader", ["list_layers", "feature_count", "feature_info"])
    @pytest.mark.parametrize(
        "path", ["data.zip/missing.geojson", "missing.zip/roads.geojson", "missing.zip"]
    )
    def test_what_is_missing_is_still_reported(self, folder, reader, path):
        """A member or an archive that is not there keeps its `FileNotFoundError`."""
        with pytest.raises(FileNotFoundError) as caught:
            getattr(FeatureCollection, reader)(path)
        assert str(caught.value) == f"{reader}: no file at {path!r}."


class TestListLayersCache:
    """C15: ``list_layers`` memoises results behind an LRU cache.

    Repeated calls on the same path must hit the cache and avoid a
    fresh ``pyogrio.list_layers`` call. ``list_layers_cache_clear``
    evicts the cache so out-of-band writes become visible.
    """

    def test_repeated_calls_hit_the_cache(self, two_layer_gpkg: Path, monkeypatch):
        import pyogrio

        FeatureCollection.list_layers_cache_clear()

        call_count = [0]
        real_list_layers = pyogrio.list_layers

        def _counting_list_layers(path):
            call_count[0] += 1
            return real_list_layers(path)

        monkeypatch.setattr(pyogrio, "list_layers", _counting_list_layers)
        FeatureCollection.list_layers(two_layer_gpkg)
        FeatureCollection.list_layers(two_layer_gpkg)
        FeatureCollection.list_layers(two_layer_gpkg)
        assert call_count[0] == 1, (
            f"expected exactly one pyogrio call, got {call_count[0]}"
        )

    def test_cache_clear_invalidates_entries(self, two_layer_gpkg: Path, monkeypatch):
        import pyogrio

        FeatureCollection.list_layers_cache_clear()

        call_count = [0]
        real_list_layers = pyogrio.list_layers

        def _counting_list_layers(path):
            call_count[0] += 1
            return real_list_layers(path)

        monkeypatch.setattr(pyogrio, "list_layers", _counting_list_layers)
        FeatureCollection.list_layers(two_layer_gpkg)
        FeatureCollection.list_layers_cache_clear()
        FeatureCollection.list_layers(two_layer_gpkg)
        assert call_count[0] == 2

    def test_different_paths_get_separate_cache_entries(
        self, tmp_path: Path, two_layer_gpkg: Path
    ):
        """Two distinct paths must not collide in the cache."""
        FeatureCollection.list_layers_cache_clear()

        gdf = gpd.GeoDataFrame({"v": [1]}, geometry=[Point(0, 0)], crs="EPSG:4326")
        solo = tmp_path / "solo.geojson"
        gdf.to_file(solo, driver="GeoJSON")

        multi = FeatureCollection.list_layers(two_layer_gpkg)
        single = FeatureCollection.list_layers(solo)
        assert set(multi) == {"rivers", "lakes"}
        assert len(single) == 1
        # Re-querying the first path still returns the multi-layer list.
        again = FeatureCollection.list_layers(two_layer_gpkg)
        assert set(again) == {"rivers", "lakes"}

    def test_cache_returns_fresh_list_not_shared_instance(self, two_layer_gpkg: Path):
        """C15: the public method returns a fresh list each call.

        Test scenario:
            The LRU cache stores a tuple internally, but the public
            boundary materialises a new list so a caller mutating the
            result does not corrupt a cached tuple or affect later
            callers. Mutating the first returned list must not
            influence the second.
        """
        FeatureCollection.list_layers_cache_clear()
        first = FeatureCollection.list_layers(two_layer_gpkg)
        first.append("mutated")
        second = FeatureCollection.list_layers(two_layer_gpkg)
        assert "mutated" not in second, (
            "mutation of returned list leaked into cached value"
        )
        assert set(second) == {"rivers", "lakes"}


class TestListLayersMissingFile:
    """C29: ``list_layers`` raises ``FileNotFoundError`` naming the path.

    The old behaviour produced a generic ``VectorDriverError("Failed
    to open datasource")`` that gave the caller no hint of whether
    the file was missing, unreadable, or in an unsupported format.
    The pre-check now surfaces the specific cause for local paths.
    """

    def test_missing_local_path_raises_file_not_found(self, tmp_path: Path):
        nonexistent = tmp_path / "does_not_exist.gpkg"
        FeatureCollection.list_layers_cache_clear()
        with pytest.raises(FileNotFoundError, match="does_not_exist"):
            FeatureCollection.list_layers(nonexistent)

    def test_missing_local_error_names_the_path(self, tmp_path: Path):
        nonexistent = tmp_path / "rivers.gpkg"
        FeatureCollection.list_layers_cache_clear()
        with pytest.raises(FileNotFoundError) as exc_info:
            FeatureCollection.list_layers(nonexistent)
        assert str(nonexistent) in str(exc_info.value) or (
            "rivers.gpkg" in str(exc_info.value)
        ), f"error should name the missing path; got: {exc_info.value}"


class TestSchemaIncludesCRS:
    """C30: the schema dict includes the CRS under the ``crs`` key."""

    def test_schema_has_crs(self, points_fc: FeatureCollection):
        sch = points_fc.schema
        assert "crs" in sch
        assert sch["crs"] is not None
        # points_fc uses EPSG:4326 by convention in this test file.
        assert sch["crs"].to_epsg() == 4326

    def test_schema_crs_is_none_for_crs_less_fc(self):
        from shapely.geometry import box as _box

        fc = FeatureCollection(
            gpd.GeoDataFrame({"v": [1]}, geometry=[_box(0, 0, 1, 1)])
        )
        assert fc.schema["crs"] is None
