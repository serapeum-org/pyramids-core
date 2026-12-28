"""Tests for the `pyramids fetch` (OGC) command group.

The readers are replaced by stand-ins that record what they were given, so these tests hold the wiring: every flag
reaches the reader, inside the option object that carries it. One test reads from a local mock WCS server instead.
A live smoke test sits behind the `live` marker.
"""

from __future__ import annotations

import argparse
import inspect
import os

import pytest

from pyramids.cli import _build_parser, main
from pyramids.dataset import Dataset
from pyramids.feature import FeatureCollection
from pyramids.ogc import OgcOutput, OgcService, OgcWindow
from tests.cli.conftest import assert_one_line_error
from tests.dataset.remote.wcs_mock_server import WcsMock

pytestmark = pytest.mark.core

_BBOX = ["--bbox", "0", "0", "1", "1"]
_URL = "https://host/service"

# What each command needs besides the endpoint and the output, and the reader behind it.
_REQUIRED = {
    "wms": ["--layers", "L", *_BBOX, "--size", "8", "8"],
    "wcs": ["--coverage", "dem", *_BBOX],
    "wmts": ["--layer", "L", *_BBOX],
    "ogc-coverages": ["--coverage", "dem", *_BBOX],
    "wfs": ["--typename", "T"],
}
_READERS = {
    "wms": Dataset.from_wms,
    "wcs": Dataset.from_wcs,
    "wmts": Dataset.from_wmts,
    "ogc-coverages": Dataset.from_ogc_coverages,
    "wfs": FeatureCollection.from_wfs,
}
_RASTER_COMMANDS = [command for command in _READERS if command != "wfs"]

# Reader parameters that a command deliberately leaves to Python.
_ONLY_IN_PYTHON = {
    "wms": {"image_format", "bands"},
    "wcs": {"extra_params", "direct", "subset_axes"},
    "wmts": set(),
    "ogc-coverages": set(),
    "wfs": {"where", "max_features"},
}


class _Features:
    """A stand-in for fetched features: records the driver and touches the output."""

    driver = None

    def to_file(self, path, driver=None):
        """Write an empty file.

        Args:
            path: Where to write.
            driver: The OGR driver the command chose.
        """
        self.driver = driver
        with open(path, "wb"):
            pass


@pytest.fixture
def calls(monkeypatch) -> list[tuple]:
    """Replace every reader by one that records `(endpoint, keywords)`.

    Args:
        monkeypatch: Restores the readers.

    Returns:
        list[tuple]: The recorded calls. A fetched feature collection is appended to
            its call.
    """
    recorded: list[tuple] = []

    def record(endpoint, **keywords):
        features = _Features()
        recorded.append((endpoint, keywords, features))
        return features

    for reader in ("from_wms", "from_wcs", "from_wmts", "from_ogc_coverages"):
        monkeypatch.setattr(f"pyramids.cli_ogc.Dataset.{reader}", staticmethod(record))
    monkeypatch.setattr(
        "pyramids.cli_ogc.FeatureCollection.from_wfs", staticmethod(record)
    )
    return recorded


def _fetch(command: str, tmp_path, *flags: str, name: str | None = None) -> int:
    """Run `pyramids fetch <command>` with its required flags and `flags`.

    Args:
        command: The subcommand.
        tmp_path: Directory to write into.
        *flags: Further flags.
        name: Name of the output file.

    Returns:
        int: The exit code.
    """
    output = tmp_path / (name or ("o.geojson" if command == "wfs" else "o.tif"))
    return main(["fetch", command, _URL, str(output), *_REQUIRED[command], *flags])


def _fetch_parser(command: str) -> argparse.ArgumentParser:
    """Return the parser of `pyramids fetch <command>`.

    Args:
        command: The subcommand.
    """
    parser = _build_parser()
    for name in ("fetch", command):
        action = next(
            a for a in parser._actions if isinstance(a, argparse._SubParsersAction)
        )
        parser = action.choices[name]
    return parser


@pytest.mark.parametrize("command", _READERS)
class TestEveryCommand:
    """What the five commands have in common."""

    def test_every_reader_parameter_is_a_flag_or_left_out_on_purpose(self, command):
        """A parameter the reader takes is offered by the command, under the same name.

        Args:
            command: The subcommand.
        """
        offered = {action.dest for action in _fetch_parser(command)._actions}
        taken = set(inspect.signature(_READERS[command]).parameters)
        assert taken - offered == _ONLY_IN_PYTHON[command]

    def test_the_endpoint_alone_leaves_every_default_to_the_library(
        self, command, calls, tmp_path
    ):
        """Without `--auth` and `--timeout` the service is the one the endpoint describes.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch(command, tmp_path) == 0
        assert calls[0][0] == OgcService(_URL)

    def test_auth_and_timeout_reach_the_service(self, command, calls, tmp_path):
        """`--auth` and `--timeout` are carried by the service object.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert (
            _fetch(command, tmp_path, "--auth", "me", "secret", "--timeout", "120") == 0
        )
        assert calls[0][0] == OgcService(_URL, auth=("me", "secret"), timeout=120.0)

    def test_auth_and_timeout_can_come_from_a_config_file(
        self, command, calls, tmp_path
    ):
        """A config file supplies the credentials, so that they are not typed.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        config = tmp_path / "pyramids.yaml"
        config.write_text(
            f"fetch:\n  {command}:\n    auth: [me, secret]\n    timeout: 120\n",
            encoding="utf-8",
        )
        output = tmp_path / ("o.geojson" if command == "wfs" else "o.tif")
        argv = ["fetch", command, _URL, str(output), *_REQUIRED[command]]
        assert main(["--config", str(config), *argv]) == 0
        assert calls[0][0] == OgcService(_URL, auth=("me", "secret"), timeout=120)

    def test_a_config_file_with_half_the_credentials_is_refused(
        self, command, calls, tmp_path, capsys
    ):
        """One value for `auth` is a clear error that names the entry, and nothing is fetched.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
            capsys: Captures stderr.
        """
        config = tmp_path / "pyramids.yaml"
        config.write_text(f"fetch:\n  {command}:\n    auth: [me]\n", encoding="utf-8")
        argv = ["fetch", command, _URL, str(tmp_path / "o.tif"), *_REQUIRED[command]]
        rc = main(["--config", str(config), *argv])
        err = capsys.readouterr().err
        assert_one_line_error(rc, err)
        assert f"[fetch.{command}] auth expects 2 values, got 1" in err
        assert calls == []

    def test_an_existing_output_is_refused_before_anything_is_fetched(
        self, command, calls, tmp_path, capsys
    ):
        """Without `--overwrite` no request is made.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
            capsys: Captures stderr.
        """
        name = "o.geojson" if command == "wfs" else "o.tif"
        (tmp_path / name).write_text("kept")
        assert_one_line_error(_fetch(command, tmp_path), capsys.readouterr().err)
        assert calls == []
        assert _fetch(command, tmp_path, "--overwrite") == 0

    def test_a_missing_required_flag_is_rejected(self, command, tmp_path):
        """argparse exits before the command runs.

        Args:
            command: The subcommand.
            tmp_path: Directory to write into.
        """
        with pytest.raises(SystemExit) as stopped:
            main(["fetch", command, _URL, str(tmp_path / "o.tif")])
        assert stopped.value.code == 2


@pytest.mark.parametrize("command", _RASTER_COMMANDS)
class TestEveryRasterCommand:
    """The four commands that write a raster share the window and the output."""

    def test_the_window_and_output_use_the_library_defaults(
        self, command, calls, tmp_path, capsys
    ):
        """With the required flags only, the objects hold nothing but the box and the path.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
            capsys: Captures stdout.
        """
        assert _fetch(command, tmp_path) == 0
        keywords = calls[0][1]
        path = str(tmp_path / "o.tif")
        assert keywords["bbox"] == OgcWindow((0.0, 0.0, 1.0, 1.0))
        assert keywords["output"] == OgcOutput(path)
        assert capsys.readouterr().out == f"wrote {path}\n"

    def test_the_result_can_be_reprojected(self, command, calls, tmp_path):
        """`--output-crs` and `--resample` are carried by the output object.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        flags = ["--output-crs", "EPSG:3035", "--resample", "bilinear"]
        assert _fetch(command, tmp_path, *flags) == 0
        assert calls[0][1]["output"] == OgcOutput(
            str(tmp_path / "o.tif"), crs="EPSG:3035", resample="bilinear"
        )


class TestOwnFlags:
    """Flags that belong to some of the commands."""

    @pytest.mark.parametrize("command", ["wcs", "wmts", "ogc-coverages"])
    def test_resolution_reaches_the_window(self, command, calls, tmp_path):
        """`--resolution` is carried by the window object.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch(command, tmp_path, "--resolution", "0.5") == 0
        assert calls[0][1]["bbox"].resolution == 0.5

    @pytest.mark.parametrize("section", ["defaults", "command"])
    @pytest.mark.parametrize(
        "configured, flag, size, resolution",
        [
            ("resolution: 0.1", ["--size", "8", "8"], (8, 8), None),
            ("size: [4, 4]", ["--resolution", "10"], None, 10.0),
        ],
        ids=["resolution-configured", "size-configured"],
    )
    def test_a_wms_grid_on_the_command_line_replaces_a_configured_one(
        self, configured, flag, size, resolution, section, calls, tmp_path
    ):
        """`--size` and `--resolution` exclude each other, so a configured one must not come on top.

        Args:
            configured: The option in the config file.
            flag: The option on the command line.
            size: The size the reader must get, if any.
            resolution: The resolution the reader must get, if any.
            section: Whether the file sets it for every command, or for this one.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        config = tmp_path / "pyramids.yaml"
        head = "defaults:\n  " if section == "defaults" else "fetch:\n  wms:\n    "
        config.write_text(f"{head}{configured}\n", encoding="utf-8")
        output = str(tmp_path / "o.tif")
        argv = ["--config", str(config), "fetch", "wms", _URL, output, "--layers", "L"]
        assert main([*argv, *_BBOX, *flag]) == 0
        assert calls[0][1].get("size") == size
        assert calls[0][1]["bbox"].resolution == resolution

    def test_a_flag_given_as_zero_is_not_taken_for_a_missing_one(self, calls, tmp_path):
        """The library gets the zero, and decides what it means.

        Args:
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch("wcs", tmp_path, "--resolution", "0", "--timeout", "0") == 0
        service, keywords, _ = calls[0]
        assert service.timeout == 0.0
        assert keywords["bbox"].resolution == 0.0

    @pytest.mark.parametrize(
        "command, crs",
        [
            *((command, "the CRS of --crs") for command in ("wms", "wcs", "wmts")),
            ("ogc-coverages", "lon/lat"),
            ("wfs", "the layer's own CRS"),
        ],
    )
    def test_help_says_which_crs_the_box_is_in(self, command, crs):
        """The readers differ, and a box in the wrong CRS selects nothing without an error.

        Args:
            command: The subcommand.
            crs: How the help names the CRS of `--bbox`.
        """
        actions = _fetch_parser(command)._actions
        box = next(a for a in actions if "--bbox" in a.option_strings)
        assert f"in {crs}" in box.help
        offers_crs = any("--crs" in a.option_strings for a in actions)
        assert offers_crs == ("--crs" in crs)

    @pytest.mark.parametrize("command", ["wms", "wcs", "wmts"])
    def test_the_box_can_be_in_another_crs(self, command, calls, tmp_path):
        """`--crs` is carried by the window object.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch(command, tmp_path, "--crs", "EPSG:3857") == 0
        assert calls[0][1]["bbox"].crs == "EPSG:3857"

    @pytest.mark.parametrize(
        "command, flags, expected",
        [
            ("wms", [], {"layers": "L", "size": (8, 8)}),
            ("wms", ["--version", "1.1.1"], {"version": "1.1.1"}),
            ("wcs", [], {"coverage": "dem"}),
            (
                "wcs",
                ["--coverage-crs", "+proj=igh", "--version", "1.0.0"],
                {"coverage_crs": "+proj=igh", "version": "1.0.0"},
            ),
            ("wcs", ["--wcs-format", "GEOTIFF"], {"wcs_format": "GEOTIFF"}),
            ("wmts", [], {"layer": "L"}),
            (
                "wmts",
                ["--tile-matrix-set", "Google", "--layer-crs", "4326"],
                {"tile_matrix_set": "Google", "layer_crs": "4326"},
            ),
            ("ogc-coverages", ["--coverage-crs", "4326"], {"coverage_crs": "4326"}),
            ("wfs", _BBOX, {"typename": "T", "bbox": (0.0, 0.0, 1.0, 1.0)}),
            (
                "wfs",
                ["--output-crs", "3857", "--version", "2.0.0"],
                {"output_crs": "3857", "version": "2.0.0"},
            ),
        ],
    )
    def test_a_flag_reaches_its_reader(self, command, flags, expected, calls, tmp_path):
        """A given flag is passed on under the reader's own name.

        Args:
            command: The subcommand.
            flags: The flags to add.
            expected: Keywords the reader must receive.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch(command, tmp_path, *flags) == 0
        assert expected.items() <= calls[0][1].items()

    @pytest.mark.parametrize("command", _READERS)
    def test_a_flag_that_is_not_given_is_not_passed_on(self, command, calls, tmp_path):
        """The reader's own defaults apply, so nothing is passed for a missing flag.

        Args:
            command: The subcommand.
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch(command, tmp_path) == 0
        assert None not in calls[0][1].values()

    def test_wms_takes_a_resolution_in_place_of_a_size(self, calls, tmp_path):
        """`fetch wms --resolution` sets the grid through the window, without a size.

        Args:
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        argv = ["fetch", "wms", _URL, str(tmp_path / "o.tif"), "--layers", "L", *_BBOX]
        assert main([*argv, "--resolution", "10"]) == 0
        assert calls[0][1]["bbox"].resolution == 10.0
        assert "size" not in calls[0][1]
        with pytest.raises(SystemExit):
            main(argv)


class TestFetchWfs:
    """`pyramids fetch wfs` writes features, so it chooses an OGR driver."""

    def test_the_driver_follows_the_extension(self, calls, tmp_path):
        """A `.gpkg` output is not written as GeoJSON.

        Args:
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
        """
        assert _fetch("wfs", tmp_path, name="roads.gpkg") == 0
        assert calls[0][2].driver == "gpkg"

    def test_an_unknown_extension_needs_a_driver(self, calls, tmp_path, capsys):
        """An extension without a known driver is a user error.

        Args:
            calls: The recorded reader calls.
            tmp_path: Directory to write into.
            capsys: Captures stderr.
        """
        rc = _fetch("wfs", tmp_path, name="roads.weird")
        err = capsys.readouterr().err
        assert_one_line_error(rc, err)
        assert "cannot infer a vector driver" in err
        assert _fetch("wfs", tmp_path, "--driver", "GML", name="roads.weird") == 0
        assert calls[-1][2].driver == "GML"


def test_wcs_reads_from_a_server_with_the_new_flags(tmp_path):
    """`--resolution`, `--output-crs` and `--resample` shape a coverage that is really read.

    Args:
        tmp_path: Directory to write into.
    """
    output = str(tmp_path / "o.tif")
    with WcsMock() as server:
        rc = main(
            ["fetch", "wcs", server.url, output, "--coverage", "test_cov"]
            + ["--bbox", "2", "2", "4", "4", "--resolution", "50000"]
            + ["--output-crs", "EPSG:3857", "--resample", "bilinear"]
            + ["--version", "2.0.1", "--timeout", "30"]
        )
    assert rc == 0
    raster = Dataset.read_file(output)
    assert raster.epsg == 3857
    assert raster.cell_size == pytest.approx(50000)


@pytest.mark.live
def test_wmts_reads_from_a_live_service(tmp_path):
    """A crop of a NASA GIBS layer. Run with `-m live`.

    Args:
        tmp_path: Directory to write into.
    """
    output = str(tmp_path / "gibs.tif")
    endpoint = (
        "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/1.0.0/WMTSCapabilities.xml"
    )
    layer = "MODIS_Terra_CorrectedReflectance_TrueColor"
    rc = main(
        ["fetch", "wmts", endpoint, output, "--layer", layer, "--resolution", "0.01"]
        + ["--bbox", "5", "51", "6", "52"]
    )
    assert rc == 0
    assert os.path.exists(output)
