"""Tests for `gdal_http_config`, the shared GDAL config builder for the OGC HTTP reads.

Four `src/` modules depend on it -- `dataset/_ogc_coverages.py:72`, `dataset/_wcs.py:81`,
`dataset/_wms.py:64` and `feature/_ogc.py:43` -- and until now it had no test under `tests/base/`,
its mirror home. It was exercised only incidentally, from two feature modules and one dataset
module, each through its own module's alias.

That is a placement gap rather than a coverage hole: the sub-second clamp is already guarded by the
runnable example at `base/_ogc_api.py:148-150`, which the `static` CI job executes via
`pytest --doctest-modules src`. Removing the clamp fails that sweep, so the clamp cannot regress
unnoticed even with every consumer-side copy deleted. What was missing was a test that names the
function's own contract in the package that owns it, including the boundaries none of the three
incidental copies cover.
"""

from __future__ import annotations

import pytest

from pyramids.base._ogc_api import (
    GDAL_HTTP_AUTH_VAR,
    GDAL_HTTP_MAX_RETRY,
    HTTP_RETRY_DELAY,
    gdal_http_config,
)

pytestmark = pytest.mark.core


class TestGdalHttpConfig:
    """Tests for `gdal_http_config`."""

    def test_an_unauthenticated_call_emits_no_credentials(self):
        """Without an auth pair the mapping carries no `GDAL_HTTP_USERPWD` key at all.

        Test scenario:
            `auth=None` must omit the key rather than set it empty -- GDAL treats a present
            but empty user:password as a credential and sends it.
        """
        config = gdal_http_config(None, 60.0)
        assert GDAL_HTTP_AUTH_VAR not in config, (
            f"auth=None must omit {GDAL_HTTP_AUTH_VAR} entirely, got {config}"
        )

    def test_credentials_are_emitted_as_gdals_user_password_pair(self):
        """An auth pair becomes GDAL's single colon-joined `user:password` string.

        Test scenario:
            `("ada", "s3cret")` is the pair GDAL expects joined, not two separate keys.
        """
        config = gdal_http_config(("ada", "s3cret"), 30.0)
        assert config[GDAL_HTTP_AUTH_VAR] == "ada:s3cret", (
            f"expected the colon-joined pair, got {config[GDAL_HTTP_AUTH_VAR]!r}"
        )

    def test_a_password_containing_a_colon_is_passed_through_unescaped(self):
        """A colon inside the password is not escaped -- recorded as the behaviour, not endorsed.

        Test scenario:
            GDAL splits `GDAL_HTTP_USERPWD` on the first colon, so a password with a colon
            survives; a *user* with a colon would not. Pinned so a future change to the
            joining has to be deliberate.
        """
        config = gdal_http_config(("ada", "s3c:ret"), 30.0)
        assert config[GDAL_HTTP_AUTH_VAR] == "ada:s3c:ret", (
            f"the password's colon should pass through, got {config[GDAL_HTTP_AUTH_VAR]!r}"
        )

    @pytest.mark.parametrize(
        "timeout, expected",
        [
            (60.0, "60"),
            (1.0, "1"),
            (1.9, "1"),
            (0.5, "1"),
            (0.25, "1"),
            (0.0, "1"),
            (-5.0, "1"),
        ],
        ids=[
            "whole-seconds-pass-through",
            "exactly-one-second",
            "truncated-not-rounded",
            "subsecond-clamped",
            "quarter-second-clamped",
            "zero-clamped",
            "negative-clamped",
        ],
    )
    def test_the_timeout_is_whole_seconds_and_never_zero(self, timeout, expected):
        """`GDAL_HTTP_TIMEOUT` is whole seconds clamped to `>= 1`, because GDAL reads "0" as none.

        Args:
            timeout: The timeout in seconds handed to `gdal_http_config`.
            expected: The whole-second string the config must carry.

        Test scenario:
            Covers the two boundaries the consumer-side copies miss -- `1.9` truncating to
            `"1"` rather than rounding to `"2"`, and `0.0`/negative clamping rather than
            emitting `"0"`, which GDAL would read as *no timeout* and hang the read.
        """
        config = gdal_http_config(None, timeout)
        assert config["GDAL_HTTP_TIMEOUT"] == expected, (
            f"timeout {timeout} should emit {expected!r}, got "
            f"{config['GDAL_HTTP_TIMEOUT']!r}"
        )

    def test_the_retry_knobs_mirror_the_urllib_side_constants(self):
        """The retry budget is read from the module constants, not hardcoded in the mapping.

        Test scenario:
            `http_get_with_retry` guards the urllib discovery fetch and `gdal_http_config`
            guards the driver read; both must ride out the same class of transient fault, so
            the GDAL knobs are asserted against the same constants rather than literals.
        """
        config = gdal_http_config(None, 60.0)
        assert config["GDAL_HTTP_MAX_RETRY"] == str(GDAL_HTTP_MAX_RETRY), (
            f"GDAL counts retries after the first attempt, not attempts: {config}"
        )
        assert config["GDAL_HTTP_RETRY_DELAY"] == str(HTTP_RETRY_DELAY), (
            f"the GDAL read must carry the urllib side's retry delay: {config}"
        )

    def test_the_retry_budget_values_are_pinned(self):
        """The retry constants hold their tuned values, not merely whatever the module says.

        Test scenario:
            `test_the_retry_knobs_mirror_the_urllib_side_constants` asserts the *wiring* --
            that the mapping is built from the module constants -- so it keeps passing if a
            constant is retuned. The three consumer-side tests this module replaced each pinned
            `GDAL_HTTP_RETRY_DELAY == "0.5"` as a literal, and `GDAL_HTTP_MAX_RETRY`'s `'2'`
            survives in the `_ogc_api.py` doctest while the delay appears in none. This restores
            the absolute values so retuning either is a deliberate edit here.
        """
        assert GDAL_HTTP_MAX_RETRY == 2, (
            f"GDAL counts retries after the first attempt, so the budget is "
            f"HTTP_RETRY_ATTEMPTS - 1 = 2; got {GDAL_HTTP_MAX_RETRY}"
        )
        assert HTTP_RETRY_DELAY == 0.5, (
            f"the retry delay is tuned to half a second; got {HTTP_RETRY_DELAY}"
        )

    def test_every_value_is_a_string(self):
        """GDAL config values must all be strings -- a stray int is silently ignored.

        Test scenario:
            `gdal.SetConfigOption` takes `str`; an `int` leaks through as a type error or is
            dropped depending on the binding, so the whole mapping is checked rather than the
            individual keys.
        """
        config = gdal_http_config(("ada", "s3cret"), 0.5)
        non_strings = {
            key: value for key, value in config.items() if not isinstance(value, str)
        }
        assert not non_strings, f"these config values are not strings: {non_strings}"
