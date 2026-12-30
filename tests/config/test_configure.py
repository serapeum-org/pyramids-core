"""Tests for :func:`pyramids.configure`.

DASK-5 entry point. Sets GDAL config options in the current process
and, when a dask client is given, broadcasts to every worker.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from osgeo import gdal

from pyramids import configure
from pyramids.base._configure import GDAL_CLOUD_DEFAULTS

pytestmark = pytest.mark.core

_CREDENTIAL_KEYS = (
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_NO_SIGN_REQUEST",
    "AWS_REQUEST_PAYER",
    "AWS_ACCESS_KEY_ID",
    "GS_PROJECT_ID",
    "GS_ACCESS_KEY_ID",
    "AZURE_STORAGE_ACCOUNT",
)


@pytest.fixture
def _restore_credential_config():
    """Snapshot and restore the GDAL credential config keys these tests set, so none leaks."""
    saved = {key: gdal.GetConfigOption(key) for key in _CREDENTIAL_KEYS}
    yield
    for key, value in saved.items():
        gdal.SetConfigOption(key, value)


class TestConfigureReturnValue:
    """`configure` returns the effective env dict that was applied."""

    def test_cloud_defaults_included(self):
        applied = configure(cloud_defaults=True)
        for key, value in GDAL_CLOUD_DEFAULTS.items():
            assert applied[key] == value

    def test_override_applied_after_cloud_defaults(self):
        applied = configure(cloud_defaults=True, GDAL_HTTP_MAX_RETRY="3")
        assert applied["GDAL_HTTP_MAX_RETRY"] == "3"

    def test_extra_kwargs_stringified(self):
        applied = configure(GDAL_CACHEMAX=512)
        assert applied["GDAL_CACHEMAX"] == "512"

    def test_no_args_returns_empty(self):
        applied = configure()
        assert applied == {}


class TestConfigureAppliesToGdal:
    """Each key in the returned dict is visible via gdal.GetConfigOption."""

    def test_single_option_round_trip(self):
        configure(GDAL_CACHEMAX="64")
        assert gdal.GetConfigOption("GDAL_CACHEMAX") == "64"

    def test_cloud_defaults_applied_to_gdal(self):
        configure(cloud_defaults=True)
        assert gdal.GetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN") == "EMPTY_DIR"
        assert gdal.GetConfigOption("GDAL_HTTP_MULTIRANGE") == "YES"


class TestCredentialMapping:
    """``aws=``, ``gs=``, ``azure=`` render through ``CloudConfig.as_gdal_config``."""

    def test_aws_unsigned_shortcut(self, _restore_credential_config):
        assert configure(aws={"aws_unsigned": True})["AWS_NO_SIGN_REQUEST"] == "YES"

    def test_aws_keys_upcased(self, _restore_credential_config):
        assert (
            configure(aws={"access_key_id": "AKIA123"})["AWS_ACCESS_KEY_ID"]
            == "AKIA123"
        )

    def test_no_credentials_returns_empty(self):
        assert configure() == {}

    def test_gs_unmodelled_key_prefixed(self, _restore_credential_config):
        assert configure(gs={"project_id": "my-proj"})["GS_PROJECT_ID"] == "my-proj"

    def test_azure_storage_account_mapped(self, _restore_credential_config):
        assert (
            configure(azure={"storage_account": "acct"})["AZURE_STORAGE_ACCOUNT"]
            == "acct"
        )


class TestConfigureAwsEndToEnd:
    """`configure(aws=...)` applies the rendered keys to GDAL."""

    def test_aws_unsigned_visible_in_gdal(self, _restore_credential_config):
        configure(aws={"aws_unsigned": True})
        assert gdal.GetConfigOption("AWS_NO_SIGN_REQUEST") == "YES"


class TestConfigureCloudConfigParity:
    """`configure(aws=...)` routes through CloudConfig: region mirror + mutual exclusion (#1965)."""

    def test_region_mirrors_to_aws_default_region(self, monkeypatch):
        """A stale AWS_DEFAULT_REGION in the environment must not survive ``configure(region=...)``.

        Test scenario:
            With ``AWS_DEFAULT_REGION=us-east-1`` already in the process environment,
            ``configure(aws={'region': 'eu-west-1'})`` must drive *both* ``AWS_REGION`` and
            ``AWS_DEFAULT_REGION`` to ``eu-west-1`` so GDAL cannot read the stale value and route a
            request to the wrong endpoint (a 301 PermanentRedirect).
        """
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        prev_region = gdal.GetConfigOption("AWS_REGION")
        prev_default = gdal.GetConfigOption("AWS_DEFAULT_REGION")
        gdal.SetConfigOption("AWS_DEFAULT_REGION", None)
        try:
            applied = configure(aws={"region": "eu-west-1"})
            assert applied["AWS_DEFAULT_REGION"] == "eu-west-1", (
                f"region must mirror into AWS_DEFAULT_REGION, got {applied.get('AWS_DEFAULT_REGION')!r}"
            )
            assert gdal.GetConfigOption("AWS_DEFAULT_REGION") == "eu-west-1", (
                "GDAL still reads the stale AWS_DEFAULT_REGION from the environment"
            )
        finally:
            gdal.SetConfigOption("AWS_REGION", prev_region)
            gdal.SetConfigOption("AWS_DEFAULT_REGION", prev_default)

    def test_bool_field_false_string_is_not_inverted(self, _restore_credential_config):
        """A GDAL-idiom ``'FALSE'`` for a bool field must stay False, not invert to True.

        Test scenario:
            ``bool('FALSE')`` is ``True`` in Python, so a naive coercion would flip
            ``virtual_hosting='FALSE'`` into ``AWS_VIRTUAL_HOSTING=TRUE``; the mapping must parse
            the GDAL string instead (#1983 review L1).
        """
        applied = configure(aws={"virtual_hosting": "FALSE"})
        assert applied["AWS_VIRTUAL_HOSTING"] == "FALSE", (
            f"virtual_hosting='FALSE' inverted to {applied.get('AWS_VIRTUAL_HOSTING')!r}"
        )

    def test_no_sign_request_false_string_leaves_flag_off(
        self, _restore_credential_config
    ):
        """``no_sign_request='false'`` must leave the anonymous flag unset, not enable it."""
        applied = configure(aws={"no_sign_request": "false"})
        assert "AWS_NO_SIGN_REQUEST" not in applied, (
            f"no_sign_request='false' wrongly enabled anonymous access: {applied}"
        )

    def test_anonymous_and_request_payer_rejected(self):
        """configure rejects the anon + Requester-Pays pair, as CloudConfig does.

        Test scenario:
            ``aws_no_sign_request`` and ``request_payer`` can never both succeed (AWS rejects
            anonymous access to Requester-Pays buckets), so ``configure`` must raise rather than
            silently emit a config that cannot work.
        """
        with pytest.raises(ValueError, match="mutually exclusive"):
            configure(aws={"aws_unsigned": True, "request_payer": "requester"})


class TestImportSurface:
    """`pyramids.configure` is reachable from the package root."""

    def test_importable_from_pyramids_root(self):
        import pyramids

        assert callable(pyramids.configure)


class TestWorkerPlugin:
    """Tests for :func:`pyramids.base._configure._register_worker_plugin`.

    ``configure(..., client=<dask client>)`` replays the chosen GDAL
    options on every worker via a :class:`WorkerPlugin` so distributed
    reads see the same config as the driver. These tests cover the
    client-broadcast branch of :func:`configure`.

    Both client-broadcast tests import :mod:`dask.distributed`
    internally through the ``configure`` code path, so they carry the
    ``lazy`` marker to route the test into the ``lazy`` pixi env.
    The module-level ``pytestmark = pytest.mark.core`` still applies to
    every other test in this file because ``configure`` without a
    client is pure GDAL.
    """

    def test_no_client_skips_plugin(self):
        """Default ``client=None`` must not touch any plugin API.

        Test scenario:
            When no dask client is passed, :func:`configure` is a pure
            in-process operation — no registration calls should fire.
        """
        fake_client = MagicMock()
        configure(GDAL_CACHEMAX="64")
        fake_client.register_plugin.assert_not_called()
        fake_client.register_worker_plugin.assert_not_called()

    @pytest.mark.core_only  # reaches the dask gate on purpose, with a stand-in
    def test_a_client_gets_a_plugin_that_replays_the_options(self, stub_dask):
        """`client=` registers one worker plugin, which carries the options that were set.

        Args:
            stub_dask: Stands in for dask, so this runs without it.
        """
        client = MagicMock()
        configure(client=client, GDAL_CACHEMAX="64")

        ((plugin,), options) = client.register_plugin.call_args
        assert options == {"name": "pyramids-configure"}
        assert plugin._env["GDAL_CACHEMAX"] == "64"
        assert [base.__name__ for base in type(plugin).__bases__] == ["WorkerPlugin"]
