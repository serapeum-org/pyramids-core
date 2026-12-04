"""Renames from the naming-cleanup refactor: new names work, old names deprecate."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pyramids.dataset import Dataset, GeoReference

REF = GeoReference(top_left_corner=(0, 0), cell_size=1.0, epsg=4326)


def _ds() -> Dataset:
    """A tiny 1-band raster covering x in [0, 3], y in [-2, 0]."""
    return Dataset.from_array(np.arange(6.0).reshape(1, 2, 3), geo_ref=REF)


class TestFillDomainRename:
    """`fill` is renamed to `fill_domain` (it writes the data cells, not the gaps)."""

    def test_fill_domain_returns_dataset(self):
        """`fill_domain` writes the domain cells and returns a Dataset."""
        out = _ds().analysis.fill_domain(5)
        assert isinstance(out, Dataset)

    def test_fill_is_deprecated_alias(self):
        """`fill` still works but warns and points at `fill_domain`."""
        ds = _ds()
        with pytest.warns(DeprecationWarning, match="fill_domain"):
            ds.fill(5)

    def test_engine_fill_is_deprecated_alias(self):
        """The Analysis-engine `fill` alias also warns and delegates to `fill_domain`."""
        ds = _ds()
        with pytest.warns(DeprecationWarning, match="fill_domain"):
            out = ds.analysis.fill(5)
        assert isinstance(out, Dataset)


class TestNearestCellRename:
    """`map_to_array_coordinates` -> `nearest_cell`; `array_to_map_coordinates` removed."""

    def test_nearest_cell_present(self):
        """The new name exists on Dataset."""
        assert hasattr(Dataset, "nearest_cell")

    def test_array_to_map_coordinates_removed(self):
        """The duplicate of `xy` is gone (hard removed, no alias)."""
        assert not hasattr(Dataset, "array_to_map_coordinates")

    def test_nearest_cell_is_now_a_deprecated_alias_of_rowcol(self):
        """`nearest_cell` warns and points at `rowcol`, still returning the index (#1693)."""
        ds = _ds()
        points = pd.DataFrame({"x": [0.5], "y": [-0.5]})
        with pytest.warns(DeprecationWarning, match="rowcol"):
            located = ds.cell.nearest_cell(points)
        assert np.asarray(located).tolist() == [[0, 0]]

    def test_nearest_cell_matches_rowcol_clip(self):
        """The alias returns exactly what `rowcol(points, clip=True)` returns."""
        ds = _ds()
        points = pd.DataFrame({"x": [0.5, -9.0], "y": [-0.5, 9.0]})
        with pytest.warns(DeprecationWarning, match="rowcol"):
            aliased = np.asarray(ds.cell.nearest_cell(points))
        canonical = np.asarray(ds.cell.rowcol(points, clip=True))
        assert aliased.tolist() == canonical.tolist(), (
            f"alias drifted from rowcol: {aliased.tolist()} vs {canonical.tolist()}"
        )

    def test_facades_accept_the_points_keyword(self):
        """The `Dataset` facades keep their documented `points=` keyword (#1693 M1).

        They forward to `cell.rowcol`, whose first parameter is `x`, so blind `*args`
        forwarding broke `ds.nearest_cell(points=...)` — a call the deprecation window
        promises still works.
        """
        ds = _ds()
        points = pd.DataFrame({"x": [0.5], "y": [-0.5]})
        with pytest.warns(DeprecationWarning, match="rowcol"):
            located = ds.nearest_cell(points=points)
        assert np.asarray(located).tolist() == [[0, 0]], f"got {located}"
        with pytest.warns(DeprecationWarning, match="rowcol"):
            aliased = ds.map_to_array_coordinates(points=points)
        assert np.asarray(aliased).tolist() == [[0, 0]], f"got {aliased}"

    def test_map_to_array_coordinates_is_deprecated_alias(self):
        """`map_to_array_coordinates` still works but warns and points at `rowcol`."""
        ds = _ds()
        points = pd.DataFrame({"x": [0.5], "y": [-0.5]})
        with pytest.warns(DeprecationWarning, match="rowcol"):
            ds.map_to_array_coordinates(points)

    def test_engine_map_to_array_coordinates_is_deprecated_alias(self):
        """The Cell-engine `map_to_array_coordinates` alias also warns and delegates."""
        ds = _ds()
        points = pd.DataFrame({"x": [0.5], "y": [-0.5]})
        with pytest.warns(DeprecationWarning, match="rowcol"):
            located = ds.cell.map_to_array_coordinates(points)
        assert np.asarray(located).tolist() == [[0, 0]]

    def test_rowcol_is_warning_free_on_the_table_path(self):
        """The canonical call emits no DeprecationWarning of its own."""
        ds = _ds()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            ds.cell.rowcol(pd.DataFrame({"x": [0.5], "y": [-0.5]}), clip=True)

    def test_extract_with_points_does_not_leak_an_index_deprecation(self):
        """`extract(mask=<points>)` must not fan out through a deprecated index alias.

        It carries its own `sample` deprecation; it must not add a `rowcol`/`nearest_cell`
        one on top (#1693).
        """
        ds = _ds()
        points = pd.DataFrame({"x": [0.5], "y": [-0.5]})
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ds.analysis.extract(mask=points)
        leaked = [
            str(w.message)
            for w in rec
            if issubclass(w.category, DeprecationWarning)
            and (
                "nearest_cell" in str(w.message)
                or "map_to_array_coordinates" in str(w.message)
            )
        ]
        assert leaked == [], f"extract leaked an index deprecation: {leaked}"


class TestMetadataRename:
    """The `meta_data` family collapses to one-word `metadata` names, old names deprecate."""

    @pytest.mark.parametrize(
        ("new_name", "old_name"),
        [
            ("metadata", "meta_data"),
            ("metadata_domains", "meta_data_domains"),
            ("get_metadata", "get_meta_data"),
            ("set_metadata", "set_meta_data"),
            ("band_metadata", "band_meta_data"),
        ],
    )
    def test_new_name_present_and_old_name_still_there_as_alias(
        self, new_name, old_name
    ):
        """Both names resolve on Dataset (new canonical + deprecated alias kept)."""
        assert hasattr(Dataset, new_name)
        assert hasattr(Dataset, old_name)

    def test_metadata_reads_the_default_domain(self):
        """`metadata` returns the default-domain mapping."""
        assert _ds().metadata == {}

    def test_get_metadata_matches_metadata_on_a_base_dataset(self):
        """On a base Dataset the default domain of `get_metadata` equals `metadata`."""
        ds = _ds()
        assert ds.get_metadata() == ds.metadata

    def test_band_metadata_is_one_mapping_per_band(self):
        """`band_metadata` returns one mapping per band."""
        assert _ds().bands.metadata == [{}]

    def test_meta_data_getter_is_deprecated(self):
        """The old `meta_data` attribute warns and points at `metadata`."""
        ds = _ds()
        with pytest.warns(DeprecationWarning, match="metadata"):
            _ = ds.meta_data

    def test_get_meta_data_is_deprecated(self):
        """The old `get_meta_data` method warns and points at `get_metadata`."""
        ds = _ds()
        with pytest.warns(DeprecationWarning, match="get_metadata"):
            ds.get_meta_data()

    def test_band_meta_data_is_deprecated(self):
        """The old `band_meta_data` attribute warns and points at `band_metadata`."""
        ds = _ds()
        with pytest.warns(DeprecationWarning, match="band_metadata"):
            _ = ds.band_meta_data

    def test_metadata_domains_getter_and_deprecated_alias(self):
        """`metadata_domains` returns a list of domain names; the old name warns."""
        ds = _ds()
        assert isinstance(ds.metadata_domains, list)
        with pytest.warns(DeprecationWarning, match="metadata_domains"):
            domains = ds.meta_data_domains
        assert domains == ds.metadata_domains

    def test_metadata_setter_round_trips_and_old_setter_is_deprecated(self):
        """The `metadata` setter writes default-domain tags; the `meta_data` setter warns."""
        ds = _ds()
        ds.metadata = {"SENSOR": "OLI"}
        assert ds.metadata["SENSOR"] == "OLI"
        with pytest.warns(DeprecationWarning, match="metadata"):
            ds.meta_data = {"SENSOR": "TIRS"}
        assert ds.metadata["SENSOR"] == "TIRS"

    def test_band_metadata_setter_and_old_setter_is_deprecated(self):
        """The `band_metadata` setter writes per-band tags; the old setter warns."""
        ds = _ds()
        ds.bands.metadata = [{"WAVELENGTH": "443"}]
        assert ds.bands.metadata == [{"WAVELENGTH": "443"}]
        with pytest.warns(DeprecationWarning, match="band_metadata"):
            ds.band_meta_data = [{"WAVELENGTH": "490"}]
        assert ds.bands.metadata == [{"WAVELENGTH": "490"}]

    def test_set_metadata_writes_a_named_domain_and_old_name_is_deprecated(self):
        """`set_metadata` replaces a named domain; `set_meta_data` warns and delegates."""
        ds = _ds()
        ds.set_metadata({"KEY": "V1"}, domain="MYDOMAIN")
        assert "MYDOMAIN" in ds.metadata_domains
        with pytest.warns(DeprecationWarning, match="set_metadata"):
            ds.set_meta_data({"KEY": "V2"}, domain="MYDOMAIN")
        assert ds.get_metadata("MYDOMAIN")["KEY"] == "V2"

    def test_identical_does_not_self_warn_on_meta_data(self):
        """`identical()` reads attribute tags via `metadata`, not deprecated `meta_data`.

        Test scenario:
            The attribute-comparison helper read tags with
            `getattr(ds, "meta_data")`, firing pyramids' own DeprecationWarning
            on every `identical()`/`equals` call (and raising under
            `-W error::DeprecationWarning`). It must read `metadata` instead.
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ds().identical(_ds())
        offenders = [
            str(w.message)
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and "meta_data" in str(w.message)
        ]
        assert not offenders, f"identical() self-warned on meta_data: {offenders}"


class TestBboxCollapsedIntoTotalBounds:
    """`bbox` is deprecated in favour of the canonical `total_bounds` (same box)."""

    def test_total_bounds_is_the_canonical_array(self):
        """`total_bounds` returns the box `[minx, miny, maxx, maxy]` as an ndarray."""
        tb = _ds().total_bounds
        assert isinstance(tb, np.ndarray)
        assert tb.tolist() == [0.0, -2.0, 3.0, 0.0]

    def test_bbox_is_deprecated_but_returns_the_same_box(self):
        """`bbox` still works (as a list), warns, and equals `total_bounds`."""
        ds = _ds()
        with pytest.warns(DeprecationWarning, match="total_bounds"):
            box = ds.bbox
        assert isinstance(box, list)
        assert box == ds.total_bounds.tolist()
