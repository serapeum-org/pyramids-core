"""Remote rasters are read with the same GDAL settings, whichever API opens them."""

from __future__ import annotations

import copy
import http.server
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from osgeo import gdal

from pyramids.base._configure import GDAL_CLOUD_DEFAULTS
from pyramids.base.crs import sr_from_epsg
from pyramids.base.georeference import GeoReference
from pyramids.base.remote import asset_read_config, remote_read_preset
from pyramids.dataset import Dataset, DatasetCollection
from pyramids.dataset._read_settings import TypedHref, read_config, read_env
from pyramids.dataset.cog.validate import validate
from pyramids.dataset.merge import merge_rasters, stack_bands
from pyramids.dataset.stac_options import AssetRead, GroupFusion, ReadTolerance
from pyramids.stac import build_vrt_from_stac, load_asset
from pyramids.stac._vrt import _embed_source_options, _source_config
from pyramids.stac.signers import AWSRequesterPaysSigner

pytestmark = pytest.mark.core


class _CogServer(http.server.ThreadingHTTPServer):
    """Serves one COG as each asset it lists, after failing `failures` requests with a 503."""

    def __init__(self, body: bytes, failures: int = 0, ranges: bool = True) -> None:
        super().__init__(("127.0.0.1", 0), _CogHandler)
        self.ranges, self.served = ranges, set()
        self.body, self.failures, self.requested = body, failures, []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def item(self, *assets: str, suffix: str = ".tif") -> dict:
        """Return a STAC item whose assets this server holds."""
        url = f"http://127.0.0.1:{self.server_address[1]}"
        self.served |= {f"/{a}{suffix}" for a in assets}
        return {
            "id": "i",
            "properties": {"datetime": "2026-01-01T00:00:00Z"},
            "assets": {
                a: {
                    "href": f"{url}/{a}{suffix}",
                    "type": "image/tiff",
                    "raster:bands": [{"scale": 0.5, "offset": 0}],
                }
                for a in assets
            },
        }


class _CogHandler(http.server.BaseHTTPRequestHandler):
    """Answers HEAD and ranged GET requests for the server's COG."""

    def do_GET(self) -> None:  # noqa: N802
        """Serve the COG, a scheduled 503, or a 404 for anything that is not an asset."""
        self.server.requested.append(self.path)
        if self.server.failures:
            self.server.failures -= 1
            self.send_error(503)
            return
        if self.path not in self.server.served:
            self.send_error(404)
            return
        body, status = self.server.body, 200
        size = len(body)
        requested = self.headers.get("Range", "")
        if self.server.ranges and requested.startswith("bytes="):
            first, _, last = requested[6:].partition("-")
            start, stop = int(first), min(int(last or size - 1), size - 1)
            body, status = body[start : stop + 1], 206
        self.send_response(status)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
        if self.server.ranges:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_HEAD = do_GET  # noqa: N815

    def log_message(self, *args) -> None:
        """Stay quiet."""


@pytest.fixture(scope="module")
def cog() -> bytes:
    """A small COG."""
    raster = Dataset.from_array(
        np.arange(16, dtype="float32").reshape(4, 4),
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1.0, epsg=4326),
    )
    return raster.cog.to_cog_bytes()


@pytest.fixture(scope="module")
def large_cog() -> bytes:
    """A COG that does not fit in GDAL's first request, so reading it takes a second range."""
    raster = Dataset.from_array(
        np.random.default_rng(0).random((512, 512), dtype="float32"),
        geo_ref=GeoReference(top_left_corner=(0.0, 4.0), cell_size=1 / 128, epsg=4326),
    )
    return raster.cog.to_cog_bytes()


@pytest.fixture
def serve(cog, large_cog):
    """Start servers that stop when the test ends."""
    servers: list[_CogServer] = []

    def start(failures: int = 0, ranges: bool = True) -> _CogServer:
        servers.append(_CogServer(cog if ranges else large_cog, failures, ranges))
        return servers[-1]

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


class _PlainSigner:
    """A signer that returns the href as a new, plain string."""

    def sign_href(self, href: str) -> str:
        """Return the href unsigned."""
        return str(href)

    def gdal_env(self) -> dict:
        """Set no options."""
        return {}


@pytest.mark.parametrize(
    "copied", [copy.deepcopy, lambda h: pickle.loads(pickle.dumps(h))]
)
def test_a_copied_href_keeps_its_type(copied):
    href = copied(TypedHref("https://h/B04", "image/tiff"))
    assert (href, href.media_type) == ("https://h/B04", "image/tiff")


class TestTransientFailures:
    """One 503 is retried, and a dead server is given up on in seconds."""

    @pytest.mark.parametrize("api", ["validate", "load_asset"])
    def test_one_503_does_not_fail_an_open(self, serve, api):
        server = serve(failures=1)
        item = server.item("a")
        if api == "validate":
            assert validate("/vsicurl/" + item["assets"]["a"]["href"]).is_valid
        else:
            assert load_asset(item, "a").shape == (1, 4, 4)

    @pytest.mark.parametrize(
        "asset, options",
        [
            ("a", {}),
            (["a", "b"], {}),
            ("a", {"groupby": "solar_day"}),
            (
                "a",
                {
                    "groupby": "solar_day",
                    "fusion": GroupFusion(fuse_func=lambda dst, src: None),
                },
            ),
        ],
        ids=["default", "two-assets", "grouped", "fused"],
    )
    def test_one_503_does_not_fail_from_stac(self, serve, asset, options):
        server = serve(failures=1)
        item = {**server.item(*asset), "bbox": [0, 0, 4, 4]}
        cube = DatasetCollection.from_stac([item], asset=asset, **options)
        assert cube.time_length == 1
        assert server.failures == 0, "the read never reached the server"

    @pytest.mark.parametrize("tolerant", [False, True])
    def test_one_503_does_not_fail_a_later_read(self, serve, tolerant):
        """The collection reads its files after `from_stac` returns, so it keeps the settings."""
        server = serve()
        tolerance = ReadTolerance(errors_as_nodata=tolerant)
        cube = DatasetCollection.from_stac(
            [server.item("a")], asset="a", tolerance=tolerance
        )
        gdal.VSICurlClearCache()
        server.failures = 1
        assert cube.iloc(0).io.read_array().shape[-2:] == (4, 4)
        assert server.failures == 0, "the read never reached the server"

    def test_one_503_does_not_fail_the_pixels_of_a_mosaic(self, serve):
        """The mosaic opens its sources again to read them, after the build's settings are gone."""
        server = serve()
        mosaic = build_vrt_from_stac([server.item("a")], "a")
        gdal.VSICurlClearCache()
        server.failures = 1
        assert mosaic.io.read_array().shape == (4, 4)
        assert server.failures == 0, "the read never reached the server"

    def test_one_503_does_not_fail_a_merge(self, serve, tmp_path):
        server = serve(failures=1)
        sources = [a["href"] for a in server.item("a", "b")["assets"].values()]
        merge_rasters(sources, tmp_path / "out.tif")
        assert Dataset.read_file(tmp_path / "out.tif").shape == (1, 4, 4)
        assert set(server.requested) == {"/a.tif", "/b.tif"}, "the merge asked for more"

    def test_one_503_does_not_fail_a_band_stack(self, serve):
        server = serve(failures=1)
        sources = [a["href"] for a in server.item("a", "b")["assets"].values()]
        assert stack_bands(sources).band_count == 2
        assert set(server.requested) == {"/a.tif", "/b.tif"}, "the stack asked for more"

    @pytest.mark.parametrize("grouped", [False, True])
    @pytest.mark.parametrize(
        "rewrite",
        [{}, {"signer": _PlainSigner()}, {"patch_url": str}],
        ids=["as-declared", "signed", "patched"],
    )
    def test_one_503_does_not_fail_an_asset_without_an_extension(
        self, serve, rewrite, grouped
    ):
        """The declared type says it is a GeoTIFF, and it must outlive rewriting the href."""
        server = serve(failures=1)
        item = {**server.item("a", suffix=""), "bbox": [0, 0, 4, 4]}
        options = {**rewrite, "groupby": "solar_day"} if grouped else rewrite
        cube = DatasetCollection.from_stac([item], asset="a", **options)
        assert cube.iloc(0).io.read_array().shape[-2:] == (4, 4)
        assert set(server.requested) == {"/a"}

    def test_the_retry_budget_ends_within_a_minute(self):
        """GDAL multiplies the wait by up to 2.5 after each attempt, so the count is what matters."""
        preset = remote_read_preset()
        first = float(preset["GDAL_HTTP_RETRY_DELAY"])
        longest = sum(first * 2.5**i for i in range(int(preset["GDAL_HTTP_MAX_RETRY"])))
        assert longest < 60, f"a dead server would block for up to {longest:.0f} s"

    def test_configure_keeps_its_longer_budget(self):
        """`configure(cloud_defaults=True)` is opt-in, and had ten retries already."""
        assert GDAL_CLOUD_DEFAULTS == {
            **remote_read_preset(),
            "GDAL_HTTP_MAX_RETRY": "10",
        }


class TestSettingsTheCallerChose:
    """An option the caller already set wins over the shared one."""

    @pytest.fixture(autouse=True)
    def _ten_retries(self):
        with gdal.config_option("GDAL_HTTP_MAX_RETRY", "10"):
            yield

    def test_a_read_keeps_it(self):
        with asset_read_config("https://h/a.tif"):
            assert gdal.GetConfigOption("GDAL_HTTP_MAX_RETRY") == "10"
            assert gdal.GetConfigOption("GDAL_HTTP_MULTIPLEX") == "YES"

    def test_the_sources_of_a_mosaic_keep_it(self):
        assert "max_retry=10&" in _embed_source_options("https://h/a.tif", None)


@pytest.mark.parametrize("grouped", [False, True])
def test_a_merge_reads_from_a_server_without_range_requests(serve, tmp_path, grouped):
    """GDAL then downloads the whole file, as it does for any plain `http://` link."""
    server = serve(ranges=False)
    item = {**server.item("a"), "bbox": [0, 0, 4, 4]}
    if grouped:
        cube = DatasetCollection.from_stac([item], asset="a", groupby="solar_day")
        assert cube.time_length == 1
    else:
        merge_rasters([item["assets"]["a"]["href"]], tmp_path / "out.tif")
        assert Dataset.read_file(tmp_path / "out.tif").shape == (1, 512, 512)


def test_a_source_that_cannot_be_opened_is_named_as_it_was_given(serve, tmp_path):
    server = serve()
    missing = f"http://127.0.0.1:{server.server_address[1]}/missing.tif"
    with pytest.raises(RuntimeError, match=f"source 1/1 '{missing}': .*404"):
        merge_rasters([missing], tmp_path / "out.tif")


def test_a_grouped_read_keeps_the_sidecars_of_a_local_source(serve, tmp_path):
    """The requester-pays signer sets the option that would hide them."""
    server = serve()
    path = tmp_path / "local.tif"
    local = gdal.GetDriverByName("GTiff").Create(
        str(path), 4, 4, 1, gdal.GDT_Float32, ["PROFILE=BASELINE"]
    )
    local.SetGeoTransform((0.0, 1.0, 0.0, 4.0, 0.0, -1.0))
    local.SetProjection(sr_from_epsg(4326).ExportToWkt())
    local = None
    assert path.with_name("local.tif.aux.xml").exists()
    items = [{**server.item("a"), "bbox": [0, 0, 4, 4]} for _ in range(2)]
    items[1]["assets"]["a"]["href"] = str(path)
    cube = DatasetCollection.from_stac(
        items, asset="a", groupby="solar_day", signer=AWSRequesterPaysSigner()
    )
    assert cube.time_length == 1


@pytest.mark.parametrize(
    "assets, options",
    [
        (("a",), {}),
        (("a",), {"tolerance": ReadTolerance(errors_as_nodata=True)}),
        (("a", "b"), {}),
        (("a",), {"groupby": "solar_day"}),
        (
            ("a",),
            {
                "groupby": "solar_day",
                "fusion": GroupFusion(fuse_func=lambda dst, src: None),
            },
        ),
        (
            ("a",),
            {
                "groupby": "solar_day",
                "tolerance": ReadTolerance(errors_as_nodata=True),
            },
        ),
        (("a", "b"), {"tolerance": ReadTolerance(errors_as_nodata=True)}),
        (("a",), {"read": AssetRead(rescale=True)}),
    ],
    ids=[
        "default",
        "tolerant",
        "two-assets",
        "grouped",
        "fused",
        "grouped-tolerant",
        "two-assets-tolerant",
        "rescaled",
    ],
)
def test_from_stac_asks_only_for_the_assets(serve, assets, options):
    """Without the shared settings, each open also lists the directory and probes for sidecars."""
    server = serve()
    item = {**server.item(*assets), "bbox": [0, 0, 4, 4]}
    asset = assets[0] if len(assets) == 1 else list(assets)
    cube = DatasetCollection.from_stac([item], asset=asset, **options)
    cube.iloc(0).io.read_array()
    assert set(server.requested) == {f"/{a}.tif" for a in assets}


_PAYER = {"AWS_REQUEST_PAYER": "requester"}


@pytest.mark.parametrize(
    "hrefs, expected",
    [
        ("https://h/a.tif", {**remote_read_preset(), **_PAYER}),
        ("https://h/a.tif?sig=x", {**remote_read_preset(), **_PAYER}),
        ("https://h/B04", _PAYER),
        ("https://h/scene.img", _PAYER),
        ("https://h/a.nc", _PAYER),
        ("https://h/a.grib2", _PAYER),
        ("https://h/a.zarr", _PAYER),
        (["https://h/a.tif", "https://h/b.nc"], _PAYER),
        (["https://h/a.tif", "b.tif"], {**remote_read_preset(readdir=False), **_PAYER}),
        (["a.tif", "b.tif"], _PAYER),
    ],
    ids=[
        "raster",
        "signed",
        "no-extension",
        "other-raster",
        "netcdf",
        "grib",
        "zarr",
        "raster-and-netcdf",
        "mixed",
        "local",
    ],
)
def test_from_stac_uses_the_shared_settings_for_rasters_only(hrefs, expected):
    """Any other file may need the sidecar files that the settings hide, and must still open."""
    assert read_env(hrefs, _PAYER) == expected


@pytest.mark.parametrize("config", [asset_read_config, read_config])
def test_the_signer_options_reach_the_threads_that_fetch_the_bytes(config):
    """GDAL fetches ranges on threads that see only options scoped to the asset's bucket."""
    with ThreadPoolExecutor(1) as pool, config("s3://bucket/a.tif", _PAYER):
        payer, other = (
            pool.submit(
                gdal.GetPathSpecificOption, f"/vsis3/{name}/a.tif", "AWS_REQUEST_PAYER"
            ).result()
            for name in ("bucket", "unrelated")
        )
    assert (payer, other) == ("requester", None)


@pytest.mark.parametrize(
    "signer", [None, AWSRequesterPaysSigner()], ids=["none", "requester-pays"]
)
def test_a_build_with_a_local_source_keeps_its_sidecars(signer):
    """The option applies to every source, so it would hide a local file's world file."""
    env = signer.gdal_env() if signer else None
    config = _source_config(["https://h/a.tif", "C:/data/b.tif"], env).as_gdal_config()
    assert "GDAL_DISABLE_READDIR_ON_OPEN" not in config
    assert config["GDAL_HTTP_MULTIPLEX"] == "YES"
