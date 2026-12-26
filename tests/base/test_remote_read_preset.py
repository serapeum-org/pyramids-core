"""One `/vsicurl` remote-read preset, composed not copied (#2012).

The retry/multiplexing preset used to exist in four object-store copies that disagreed: a COG read
retried 3x with no HTTP/2 multiplexing while the fast-read / cloud-defaults paths multiplexed but
did not retry, so a transient 5xx lost the read on one path and survived on the other for the same
object. These pin that every path now shares `remote_read_preset()`, and that the dir-listing skip
stays a remote-only knob so a mixed local+remote VRT build keeps its local sidecars.
"""

from __future__ import annotations

import pytest

from pyramids.base.remote import (
    _REQUESTER_PAYS_GDAL_KNOBS,
    _VSICURL_FAST_READ_KNOBS,
    redact_credentials,
    remote_read_preset,
)


class TestRemoteReadPreset:
    """`remote_read_preset` is the one base; `readdir` gates the local-hostile skip."""

    def test_base_has_retries_and_multiplexing(self):
        preset = remote_read_preset()
        assert preset["GDAL_HTTP_MAX_RETRY"] == "5", preset
        assert preset["GDAL_HTTP_MULTIPLEX"] == "YES", preset
        assert preset["GDAL_DISABLE_READDIR_ON_OPEN"] == "EMPTY_DIR", preset

    def test_readdir_false_omits_the_skip(self):
        assert "GDAL_DISABLE_READDIR_ON_OPEN" not in remote_read_preset(readdir=False)

    def test_returns_a_fresh_dict(self):
        a = remote_read_preset()
        a["GDAL_HTTP_MAX_RETRY"] = "0"
        assert remote_read_preset()["GDAL_HTTP_MAX_RETRY"] == "5", (
            "preset must not share state"
        )


class TestPresetsAgree:
    """The four object-store presets now agree on retries and multiplexing (the executed defect)."""

    def _presets(self):
        from pyramids.base._configure import GDAL_CLOUD_DEFAULTS
        from pyramids.dataset.cog.options import COG_READ_DEFAULTS

        return {
            "fast_read": _VSICURL_FAST_READ_KNOBS,
            "cloud_defaults": GDAL_CLOUD_DEFAULTS,
            "cog_read": COG_READ_DEFAULTS,
        }

    @pytest.mark.parametrize("name", ["fast_read", "cloud_defaults", "cog_read"])
    def test_every_preset_retries_and_multiplexes(self, name):
        preset = self._presets()[name]
        retries = "10" if name == "cloud_defaults" else "5"
        assert preset.get("GDAL_HTTP_MAX_RETRY") == retries, f"{name}: {preset}"
        assert preset.get("GDAL_HTTP_MULTIPLEX") == "YES", f"{name}: {preset}"

    def test_requester_pays_is_the_base_plus_its_opt_in_delta(self):
        assert _REQUESTER_PAYS_GDAL_KNOBS["CPL_VSIL_CURL_USE_HEAD"] == "NO"
        assert _REQUESTER_PAYS_GDAL_KNOBS["GDAL_HTTP_MAX_RETRY"] == "5"
        # The payer flag is NOT folded into the base preset (it would bill every read).
        assert "AWS_REQUEST_PAYER" not in remote_read_preset()


class TestAssetOpenPathsAgree:
    """The STAC loader and the dataset-side materialisation install one config (#2013)."""

    def test_loader_and_dataset_paths_install_identical_config(self):
        from pyramids.base.remote import asset_read_config
        from pyramids.stac._loader import _open_config

        href = "/vsicurl/https://h/a.tif"
        env = {"AWS_REQUEST_PAYER": "requester"}
        loader_cfg = _open_config(href, "gdal", env).as_gdal_config()
        # what dataset._stac._materialise_asset now installs (it is always a raster open)
        dataset_cfg = asset_read_config(href, env).as_gdal_config()
        assert loader_cfg == dataset_cfg, (loader_cfg, dataset_cfg)
        # and it is the tuned preset, not the bare signer env the dataset path used to install
        assert loader_cfg["GDAL_HTTP_MULTIPLEX"] == "YES", loader_cfg
        assert loader_cfg["AWS_REQUEST_PAYER"] == "requester", (
            "signer env must survive and win"
        )

    def test_non_raster_remote_keeps_signer_env_only(self):
        from pyramids.base.remote import asset_read_config

        env = {"AWS_REQUEST_PAYER": "requester"}
        cfg = asset_read_config("s3://b/cube.nc", env, fast_read=False).as_gdal_config()
        assert cfg == env, "a NetCDF/Zarr open must keep its sidecars (no readdir skip)"


class TestMixedVrtKeepsLocalSidecars:
    """`_source_config` drops the readdir skip when any source is local (#2012)."""

    def test_mixed_build_omits_readdir_skip(self):
        from pyramids.stac._vrt import _source_config

        cfg = _source_config(["https://h/a.tif", "C:/data/local.tif"], None)
        assert "GDAL_DISABLE_READDIR_ON_OPEN" not in cfg.as_gdal_config(), (
            "a local source in a mixed VRT build must keep its .aux.xml / world-file sidecars"
        )

    def test_all_remote_build_keeps_readdir_skip(self):
        from pyramids.stac._vrt import _source_config

        cfg = _source_config(["https://h/a.tif", "https://h/b.tif"], None)
        assert cfg.as_gdal_config()["GDAL_DISABLE_READDIR_ON_OPEN"] == "EMPTY_DIR"


class TestRedactCredentials:
    """One redactor: masks every credential incl access_key, drops versionId, never raises (#2015)."""

    def test_masks_access_key_and_secret(self):
        out = redact_credentials("https://h/a.tif?access_key=AKIAEXAMPLE&sig=DEADBEEF")
        assert "AKIAEXAMPLE" not in out, out
        assert "DEADBEEF" not in out, out
        assert "access_key=<redacted>" in out and "sig=<redacted>" in out, out

    def test_drops_version_id(self):
        out = redact_credentials("https://h/a.tif?sv=2021&sig=X&versionId=abc123")
        assert "versionId" not in out and "abc123" not in out, out
        assert "sv=2021" in out, "a non-secret policy param stays readable"

    def test_message_with_query_is_not_truncated(self):
        msg = "Failed to open https://h/a.tif?sig=SECRET. Skipping it"
        out = redact_credentials(msg)
        assert out.endswith("Skipping it"), f"diagnostic truncated at '?': {out}"
        assert "SECRET" not in out, out

    def test_embedded_header_credential_is_masked_tail_kept(self):
        msg = "Can't open /vsicurl?header.Authorization=Bearer%20tok&url=x. Skipping it"
        out = redact_credentials(msg)
        assert "tok" not in out and out.endswith("Skipping it"), out

    @pytest.mark.parametrize("value", [None, "", "not a url", 123])
    def test_is_total_never_raises(self, value):
        redact_credentials(value)
