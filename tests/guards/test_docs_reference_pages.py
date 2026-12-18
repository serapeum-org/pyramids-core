"""Guard meta-test: a reference page renders the methods the class actually offers.

`MeshDataset` is assembled from a mixin, so *every* one of its ~20 spatial, morphology,
interop and regrid methods is an inherited member rather than one defined in the class
body. mkdocstrings renders only a class's own members unless the page asks for the
inherited ones, so a page that leaves `inherited_members` unset documents a `MeshDataset`
with none of those methods on it — and nothing in a behaviour test notices, because the
methods work perfectly; only the rendered page is empty.

This is a static check on the page's mkdocstrings options plus the live class, so it needs
no docs build and no optional dependency.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import yaml

from pyramids.netcdf.ugrid import MeshDataset

pytestmark = pytest.mark.core

_REPO_ROOT = Path(__file__).parents[2]
_UGRID_DATASET_PAGE = (
    _REPO_ROOT / "docs" / "reference" / "netcdf" / "ugrid" / "dataset.md"
)


def _inherited_public_methods(cls: type) -> list[str]:
    """Public methods `cls` offers but does not define in its own body."""
    return sorted(
        name
        for name, _ in inspect.getmembers(cls, callable)
        if not name.startswith("_") and name not in vars(cls)
    )


def _mkdocstrings_options(page: Path, identifier: str) -> dict:
    """The options block of the `::: <identifier>` directive on `page`.

    Args:
        page: The markdown page to read.
        identifier: The dotted path the directive documents.

    Returns:
        dict: The parsed `options:` mapping, or `{}` when the directive carries none.
    """
    lines = page.read_text(encoding="utf-8").splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.strip() == f"::: {identifier}"
    )
    block = []
    for line in lines[start + 1 :]:
        if line.strip() and not line.startswith((" ", "\t")):
            break
        block.append(line)
    parsed = yaml.safe_load("\n".join(block)) or {}
    return parsed.get("options") or {}


class TestUgridDatasetReferencePage:
    """The `MeshDataset` reference page against the class it documents."""

    def test_the_facade_mixin_no_longer_supplies_public_methods(self):
        """`_MeshFacades` supplies nothing public, so `inherited_members` brings in nothing.

        Test scenario:
            This asserted the opposite until 0.90.0: "expected the facade mixin to supply at
            least 20 public methods", with `regrid` and `to_xarray` named as examples, because
            the page needs `inherited_members: true` only while the members users call live on
            the mixin rather than on the class. #1645 removed every one of them -- they were
            deprecated facades -- and `MeshDataset`'s public API is now its engine accessors
            (`mesh.interop.to_xarray` for the example above). The mixin keeps five private
            helpers, so the class is not dead, but it contributes no documented member.

            Stated as the measurement rather than deleted, so the day something public is added
            to the mixin again this fails and the page's option means something once more. The
            page itself still sets `inherited_members: true` and is now documenting the accessors
            instead -- see #1840, which owns the Mesh/NetCDF surface question.
        """
        inherited = _inherited_public_methods(MeshDataset)

        assert inherited == [], (
            f"`_MeshFacades` supplies public method(s) again: {inherited}. If that is intended, "
            "the reference page's `inherited_members` option is load-bearing once more and this "
            "test should go back to asserting a floor."
        )
        for name in ("regrid", "to_xarray"):
            assert not hasattr(MeshDataset, name), (
                f"`{name}` is back on MeshDataset's flat surface; 0.90.0 moved it to an engine "
                "accessor, so either the removal regressed or the API changed again"
            )

    def test_page_renders_inherited_members(self):
        """The page asks mkdocstrings for the inherited members.

        Test scenario:
            With `inherited_members` unset (mkdocstrings' default is False) the rendered
            page carried the class docstring and nothing else — no `regrid`, no `to_xarray`,
            no `polygonize`. The option is what puts the mixin's methods on the page.
        """
        options = _mkdocstrings_options(
            _UGRID_DATASET_PAGE, "pyramids.netcdf.ugrid.MeshDataset"
        )
        inherited_members = options.get("inherited_members")

        assert inherited_members, (
            "docs/reference/netcdf/ugrid/dataset.md must set `inherited_members` -- every "
            "public MeshDataset method comes from the _MeshFacades mixin, so the page "
            f"renders none of them without it. Current options: {sorted(options)}"
        )
