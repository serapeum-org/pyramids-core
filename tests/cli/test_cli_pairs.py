"""Tests for `KEY=VALUE` options: one splitter, one error, and what each command makes of the value."""

from __future__ import annotations

from functools import partial

import pytest

from pyramids._cli_shared import split_pair
from pyramids.cli import main
from pyramids.cli_dataset_export import _parse_creation_options
from pyramids.cli_dataset_inspect import _parse_band_color
from pyramids.cli_netcdf_cftime import _parse_coords
from pyramids.cli_netcdf_select import _dim_value_map
from pyramids.cli_netcdf_vars import _parse_coord_lists, _parse_pairs
from pyramids.cli_ugrid_interp import _parse_dim_renames
from pyramids.cli_ugrid_read import _parse_kv
from pyramids.dataset import Dataset
from tests.cli.conftest import assert_one_line_error

pytestmark = pytest.mark.core

_PARSERS = {
    "--creation-option expects KEY=VALUE": _parse_creation_options,
    "--set expects BAND=COLOR": _parse_band_color,
    "--coord expects DIM=VALUE": _parse_coords,
    "--index expects DIM=VALUE": partial(_dim_value_map, flag="--index"),
    "--map expects OLD=NEW": _parse_pairs,
    "--coord expects DIM=v1,v2,...": _parse_coord_lists,
    "--data expects NAME=VALUE": partial(_parse_kv, flag="--data"),
}


class TestSplitPair:
    """`split_pair` itself."""

    @pytest.mark.parametrize(
        "token, expected",
        [("a=b", ("a", "b")), ("a=", ("a", "")), ("a=b=c", ("a", "b=c"))],
    )
    def test_the_first_equals_sign_separates(self, token, expected):
        """The value may be empty, and may contain `=`.

        Args:
            token: The token.
            expected: Its two halves.
        """
        assert split_pair(token, "--tag") == expected

    @pytest.mark.parametrize("token", ["plain", "=b", "=", ""])
    def test_a_token_without_a_key_is_refused(self, token):
        """The error names the option, the shape and the token.

        Args:
            token: A malformed token.
        """
        with pytest.raises(ValueError) as raised:
            split_pair(token, "--index", "DIM=N")
        assert str(raised.value) == f"--index expects DIM=N, got {token!r}"


class TestEveryOption:
    """Each option that takes pairs refuses the same tokens in the same words."""

    @pytest.mark.parametrize("token", ["plain", "=1"])
    @pytest.mark.parametrize("message", _PARSERS)
    def test_a_malformed_token_is_refused(self, message, token):
        """A token without `=`, or without a key, never reaches the library.

        Args:
            message: How the error starts.
            token: A malformed token.
        """
        with pytest.raises(ValueError) as raised:
            _PARSERS[message]([token])
        assert str(raised.value) == f"{message}, got {token!r}"

    @pytest.mark.parametrize("token", ["plain", "=new", "old=", "a=b=c"])
    def test_a_mesh_rename_needs_two_plain_names(self, token):
        """`mesh advanced rename-dims --map` also refuses an empty or a doubtful new name.

        Args:
            token: A token that is not `OLD=NEW`.
        """
        with pytest.raises(ValueError, match="--map expects OLD=NEW, got"):
            _parse_dim_renames([token])

    def test_a_tool_parameter_is_refused(self, cli_raster, tmp_path, capsys):
        """`process apply --set` takes the same form.

        Args:
            cli_raster: Path of a small raster.
            tmp_path: Directory for the output.
            capsys: Captures stderr.
        """
        argv = ["process", "apply", "slope", cli_raster, str(tmp_path / "o.tif")]
        rc = main([*argv, "--set", "plain"])
        err = capsys.readouterr().err
        assert_one_line_error(rc, err)
        assert err == "error: --set expects KEY=VALUE, got 'plain'\n"


class TestEditInfo:
    """`raster edit-info --tag` used to report success for a tag without `=`, and store nothing."""

    @pytest.mark.parametrize("tag", ["plain", "=value"])
    def test_a_malformed_tag_leaves_the_file_as_it_was(self, tag, cli_raster, capsys):
        """The tag is refused before `--crs`, given in the same command, is applied.

        Args:
            tag: A malformed tag.
            cli_raster: Path of a small raster in EPSG:4326.
            capsys: Captures stderr.
        """
        argv = ["raster", "edit-info", cli_raster, "--crs", "EPSG:3857", "--tag", tag]
        rc = main(argv)
        err = capsys.readouterr().err
        assert_one_line_error(rc, err)
        assert err == f"error: --tag expects KEY=VALUE, got {tag!r}\n"
        assert Dataset.read_file(cli_raster).epsg == 4326

    def test_an_empty_value_clears_the_tag(self, cli_raster):
        """`--tag units=` is well formed, and removes the tag it names.

        Args:
            cli_raster: Path of a small raster.
        """
        for tag, stored in (("units=m", "m"), ("units=", None)):
            assert main(["raster", "edit-info", cli_raster, "--tag", tag]) == 0
            tags = Dataset.read_file(cli_raster).raster.GetMetadata()
            assert tags.get("units") == stored
