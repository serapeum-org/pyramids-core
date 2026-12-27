"""A mesh and a raster over the same cells give the same STAC geometry, bbox and `proj:` fields."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from shapely.geometry import shape

from pyramids.base.georeference import GeoReference
from pyramids.dataset import Dataset
from pyramids.netcdf.ugrid import MeshDataset
from pyramids.stac import Footprint

pytestmark = pytest.mark.core

GAP = np.nan
ITEM = {"asset_href": "s3://b/a", "datetime": "2020-01-01T00:00:00Z"}

#: West edge, south edge, cell size, EPSG code and the cell values of one row or more.
EXTENTS = [
    pytest.param(5.0, 50.0, 1.0, 4326, [[1, 2, 3], [4, 5, 6]], id="geographic"),
    pytest.param(5.0, 50.0, 1.0, 4326, [[1, GAP, 3], [4, GAP, 6]], id="with-a-gap"),
    pytest.param(5e5, 5.4e6, 1e3, 32633, [[1, 2, 3], [4, GAP, 6]], id="utm"),
    pytest.param(178.0, -10.0, 1.0, 4326, [[1, 1, 1, 1]], id="runs-past-180"),
    pytest.param(181.0, -10.0, 1.0, 4326, [[1, 1, 1]], id="wholly-past-180"),
    pytest.param(7e5, 1e5, 5e4, 32660, [[1, 1, 1, 1, 1]], id="utm-across-180"),
    pytest.param(-180.0, -90.0, 60.0, 4326, [[1] * 6] * 3, id="global"),
    pytest.param(7e5, 1e5, 5e4, 32660, [[1, 1, GAP, 1, 1]], id="gap-at-180"),
    pytest.param(
        7e5, 1e5, 5e4, 32660, [[1] * 5, [1, 1, GAP, 1, 1], [1] * 5], id="hole"
    ),
    pytest.param(3339584.7237979, 1e5, 5e4, 3832, [[1] * 5], id="starts-at-180"),
    pytest.param(-183.0, -10.0, 1.0, 4326, [[1] * 5], id="below-minus-180"),
    pytest.param(0.0, -90.0, 60.0, 4326, [[1] * 6] * 3, id="global-0-to-360"),
]


def _raster(west, south, size, epsg, values) -> Dataset:
    """The cells as a north-up raster."""
    cells = np.asarray(values, dtype="float64")
    north = south + size * len(cells)
    return Dataset.from_array(
        cells,
        geo_ref=GeoReference(geo=(west, size, 0.0, north, 0.0, -size), epsg=epsg),
        no_data_value=np.nan,
    )


def _mesh(west, south, size, epsg, values) -> MeshDataset:
    """The same cells as square faces, counted from the south-west corner."""
    cells = np.asarray(values, dtype="float64")
    rows, columns = cells.shape
    x, y = np.meshgrid(
        west + size * np.arange(columns + 1), south + size * np.arange(rows + 1)
    )
    corner = np.arange(rows * (columns + 1)).reshape(rows, columns + 1)[:, :-1].ravel()
    faces = corner[:, None] + np.array([0, 1, columns + 2, columns + 1])
    return MeshDataset.from_arrays(
        node_x=x.ravel(),
        node_y=y.ravel(),
        face_node_connectivity=faces,
        data={"v": cells[::-1].ravel()},
        epsg=epsg,
    )


def _densified(size: float) -> Footprint:
    """The outline of the data with three vertices added to the side of a cell."""
    return Footprint(mode="data", densify=size / 4)


@pytest.mark.parametrize("mode", ["bbox", "data", "densified"])
@pytest.mark.parametrize(("west", "south", "size", "epsg", "values"), EXTENTS)
def test_the_items_agree(west, south, size, epsg, values, mode):
    """Same bbox, same area on the ground and same `proj:` values, also across the 180 line."""
    extent = (west, south, size, epsg, values)
    footprint = Footprint(mode=mode) if mode != "densified" else _densified(size)
    raster = _raster(*extent).io.to_stac_item("a", footprint=footprint, **ITEM)
    mesh = _mesh(*extent).io.to_stac_item("a", footprint=footprint, **ITEM)

    assert mesh["bbox"] == raster["bbox"]
    # The outline of the faces keeps a vertex per face corner, so on a projected CRS its edges
    # follow the curvature a little more closely than the raster's do.
    outline, expected = shape(mesh["geometry"]), shape(raster["geometry"])
    assert outline.symmetric_difference(expected).area < 1e-3 * expected.area
    grid_only = {"proj:shape", "proj:transform"}
    shared = raster["properties"].keys() - grid_only
    assert mesh["properties"].keys() == shared
    assert {k: raster["properties"][k] for k in shared} == mesh["properties"]
    assert mesh["stac_extensions"] == raster["stac_extensions"][:1]
    assert mesh["assets"]["data"].keys() <= raster["assets"]["data"].keys()


@pytest.mark.parametrize("build", [_raster, _mesh], ids=["raster", "mesh"])
class TestFallbackWarnings:
    """Each fallback warning points at the line that asked for the Item."""

    @staticmethod
    def _warnings(dataset, mode: str) -> list[tuple[str, str]]:
        """The file each warning blames, with its text."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dataset.io.to_stac_item("a", footprint=Footprint(mode=mode), **ITEM)
        return [(entry.filename, str(entry.message)) for entry in caught]

    def test_no_valid_data(self, build):
        """A dataset that is all gaps has no outline, so the rectangle is used."""
        dataset = build(5.0, 50.0, 1.0, 4326, [[GAP, GAP]])
        ((filename, message),) = self._warnings(dataset, "data")
        assert filename == __file__
        assert message.startswith("footprint='data' found no valid ")

    def test_no_crs(self, build):
        """Without a CRS neither the outline nor the rectangle can be placed."""
        dataset = build(5.0, 50.0, 1.0, 4326, [[1, 1]])
        if build is _raster:
            bare = GeoReference(geo=(5.0, 1.0, 0.0, 51.0, 0.0, -1.0), epsg=None)
            dataset = Dataset.from_array(np.ones((1, 2)), geo_ref=bare)
        else:
            dataset._crs_wkt = dataset._cached_crs = None
        outline, rectangle = self._warnings(dataset, "data")
        assert (outline[0], rectangle[0]) == (__file__, __file__)
        assert outline[1].startswith("footprint='data' needs an EPSG code")
        assert "world extent" in rectangle[1]


class TestRasterOnlyFootprintOptions:
    """A mesh has no bands and no pixels, so it refuses the two options that pick or thin them."""

    MESH = (5.0, 50.0, 1.0, 4326, [[1, GAP, 3]])

    @pytest.mark.parametrize(
        ("options", "named"),
        [
            pytest.param({"band": 3}, "band=3", id="band"),
            pytest.param({"max_samples": 10}, "max_samples=10", id="max_samples"),
            pytest.param(
                {"band": 1, "max_samples": 2}, "band=1, max_samples=2", id="both"
            ),
        ],
    )
    def test_an_outline_with_one_is_refused(self, options, named):
        """The error names what was passed and says what selects the data of a mesh.

        Test scenario:
            Both options were accepted and gave the item of a call without them.
        """
        footprint = Footprint(mode="data", **options)
        mesh = _mesh(*self.MESH)
        with pytest.raises(ValueError, match=f"{named} .*variable_name"):
            mesh.io.to_stac_item("a", footprint=footprint, **ITEM)

    def test_the_options_that_apply_still_work(self):
        """`simplify_tolerance`, `densify` and `precision` shape the outline of a mesh too."""
        footprint = Footprint(
            mode="data", simplify_tolerance=0.001, densify=0.5, precision=3
        )
        item = _mesh(*self.MESH).io.to_stac_item("a", footprint=footprint, **ITEM)
        assert item["bbox"] == [5.0, 50.0, 8.0, 51.0]
        assert item["geometry"]["type"] == "MultiPolygon"

    @pytest.mark.parametrize("build", [_raster, _mesh], ids=["raster", "mesh"])
    def test_the_rectangle_reads_neither(self, build):
        """In `"bbox"` mode no data is outlined, so both kinds of dataset leave them unread."""
        item = build(*self.MESH).io.to_stac_item
        footprint = Footprint(mode="bbox", band=3, max_samples=10)
        assert item("a", footprint=footprint, **ITEM) == item("a", **ITEM)
