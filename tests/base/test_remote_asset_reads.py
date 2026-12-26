"""Remote rasters are read with the same GDAL settings, whichever API opens them."""

from __future__ import annotations

import http.server
import threading

import numpy as np
import pytest

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset, DatasetCollection
from pyramids.dataset.stac_options import GroupFusion, ReadTolerance
from pyramids.stac._vrt import _source_config
from pyramids.stac.signers import AWSRequesterPaysSigner

pytestmark = pytest.mark.core


class _CogServer(http.server.ThreadingHTTPServer):
    """Serves one COG at any `.tif` path, after failing `failures` requests with a 503."""

    def __init__(self, body: bytes, failures: int = 0) -> None:
        super().__init__(("127.0.0.1", 0), _CogHandler)
        self.body, self.failures, self.requested = body, failures, []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def item(self, *assets: str) -> dict:
        """Return a STAC item whose assets this server holds."""
        url = f"http://127.0.0.1:{self.server_address[1]}"
        return {
            "id": "i",
            "properties": {"datetime": "2026-01-01T00:00:00Z"},
            "assets": {
                a: {"href": f"{url}/{a}.tif", "type": "image/tiff"} for a in assets
            },
        }


class _CogHandler(http.server.BaseHTTPRequestHandler):
    """Answers HEAD and ranged GET requests for the server's COG."""

    def do_GET(self) -> None:  # noqa: N802
        """Serve the COG, a scheduled 503, or a 404 for anything that is not a `.tif`."""
        self.server.requested.append(self.path)
        if self.server.failures:
            self.server.failures -= 1
            self.send_error(503)
            return
        if not self.path.endswith(".tif"):
            self.send_error(404)
            return
        body, status = self.server.body, 200
        size = len(body)
        requested = self.headers.get("Range", "")
        if requested.startswith("bytes="):
            first, _, last = requested[6:].partition("-")
            start, stop = int(first), min(int(last or size - 1), size - 1)
            body, status = body[start : stop + 1], 206
        self.send_response(status)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{stop}/{size}")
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


@pytest.fixture
def serve(cog):
    """Start servers that stop when the test ends."""
    servers: list[_CogServer] = []

    def start(failures: int = 0) -> _CogServer:
        servers.append(_CogServer(cog, failures))
        return servers[-1]

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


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
    ],
    ids=["default", "tolerant", "two-assets", "grouped", "fused"],
)
def test_from_stac_asks_only_for_the_assets(serve, assets, options):
    """Without the shared settings, each open also lists the directory and probes for sidecars."""
    server = serve()
    item = {**server.item(*assets), "bbox": [0, 0, 4, 4]}
    asset = assets[0] if len(assets) == 1 else list(assets)
    cube = DatasetCollection.from_stac([item], asset=asset, **options)
    cube.iloc(0).io.read_array()
    assert set(server.requested) == {f"/{a}.tif" for a in assets}


@pytest.mark.parametrize(
    "signer", [None, AWSRequesterPaysSigner()], ids=["none", "requester-pays"]
)
def test_a_build_with_a_local_source_keeps_its_sidecars(signer):
    """The option applies to every source, so it would hide a local file's world file."""
    env = signer.gdal_env() if signer else None
    config = _source_config(["https://h/a.tif", "C:/data/b.tif"], env).as_gdal_config()
    assert "GDAL_DISABLE_READDIR_ON_OPEN" not in config
    assert config["GDAL_HTTP_MULTIPLEX"] == "YES"
