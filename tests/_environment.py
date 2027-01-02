"""Keep the computer that runs the tests out of them.

The root `tests/conftest.py` and the one of the example notebooks call this before anything reads the environment.
It uses the standard library only, because `pyramids` and GDAL read some of these variables when they are imported.
"""

from __future__ import annotations

import os
import re

_CLOUD_VARIABLES = re.compile(
    r"(AWS|AZURE_STORAGE|GS|OSS|SWIFT)_|(GOOGLE_APPLICATION_CREDENTIALS|AZURE_NO_SIGN_REQUEST)$"
)


def isolate_from_the_computer() -> None:
    """Take away the developer's cloud keys, and the network of PROJ.

    - GDAL reads keys from the environment and from `~/.aws`. They would sign the requests of the tests, and a
      comparison that fails would print the ones in the environment. No test needs one: the live tests read public
      services.
    - The conda environments set `PROJ_NETWORK=ON`, and PROJ then downloads datum grids while a test runs. In a
      parallel run on Linux, the test that needed one got an infinite coordinate instead. Without the network, PROJ
      uses the transformations that it ships.
    """
    for name in [name for name in os.environ if _CLOUD_VARIABLES.match(name)]:
        del os.environ[name]
    # GDAL has a name of its own for the first file, and botocore uses the other one.
    for name in (
        "CPL_AWS_CREDENTIALS_FILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
    ):
        os.environ[name] = os.devnull
    os.environ["PROJ_NETWORK"] = "OFF"
